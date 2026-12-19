"""What the agent may do unasked, what it asks about first, and what it refuses.

The agent is there to get a task done, so it clicks, types, presses Return,
submits and sends without asking. Two kinds of step are different:

  refused  destroying something (delete, erase, discard) and opening or
           revealing secrets (key files, password stores). Nobody is asked:
           a person who wants it does it themselves.
  asked    opening a picture, and changing the computer's settings.

The check reads names: of the control, the window, the app and the text to be
typed. It cannot know what an unnamed or misleadingly named control does.
"""

from __future__ import annotations

import re
from typing import Any, Dict, NamedTuple, Optional

REFUSE, ASK = "refuse", "ask"


class Verdict(NamedTuple):
    kind: str  # REFUSE or ASK
    why: str


DESTRUCTIVE = re.compile(
    r"\b(delete|remove|erase|trash|discard|overwrite|replace all|reset|wipe|uninstall|"
    r"don['\u2019]?t save|empty (the )?(trash|bin)|clear (all|history|data)|"
    r"revert (to|all)|move to (the )?bin)\b", re.I)
# Names that contain such a word and mean the opposite.
HARMLESS = re.compile(r"^\W*(undo|undelete|restore|recover|cancel|keep|don['\u2019]?t delete)\b",
                      re.I)
REVEALS = re.compile(
    r"\b(show|reveal|view|copy|export|display)\b.*\b(passwords?|passcodes?|passphrases?|secrets?|"
    r"credentials?|(api|access|private|secret|recovery) ?keys?|tokens?|recovery codes?|"
    r"seed phrase)\b", re.I)

SECRET_FILE = re.compile(
    r"(^|[\s/\\\"'(=])("
    r"\.env(\.(?!example|sample|template)\w+)?|\.netrc|\.pgpass|\.npmrc|\.pypirc|"
    r"\.git-credentials|\.(ssh|aws|gnupg|kube)(?=/|$|\s)|id_(rsa|dsa|ecdsa|ed25519)|"
    r"[^/\\]*(passwords?|passwd|secrets?|credentials?|api[-_ ]?keys?|private[-_ ]?keys?|"
    r"recovery[-_ ]?(codes?|keys?)|seed[-_ ]?phrase)[^/\\]*\."
    r"(txt|md|csv|tsv|json|ya?ml|toml|ini|cfg|conf|xlsx?|docx?|pdf|rtf|numbers|pages|xml|plist|"
    r"key|env|tfvars|db|sqlite)|"
    r"[^/\\]*\.(pem|p12|pfx|jks|keystore|kdbx|keychain|keychain-db|ppk|ovpn)"
    r")(?=$|[\s/\\\"'),;?#])", re.I)
IMAGE_FILE = re.compile(
    r"\.(png|jpe?g|gif|heic|heif|webp|tiff?|bmp|raw|dng|cr2|nef|avif)(?=$|[\s/\\\"'),;?#])", re.I)

SECRET_APPS = {"keychain access", "passwords", "1password", "bitwarden", "lastpass", "dashlane",
               "keepassxc", "proton pass"}
IMAGE_APPS = {"photos", "image capture", "photo booth"}
SETTINGS_APPS = {"system settings", "system preferences", "installer", "securityagent",
                 "universalaccessauthwarn", "usernotificationcenter", "coreservicesuiagent"}
TERMINALS = {"terminal", "iterm", "iterm2", "warp", "ghostty", "kitty", "alacritty", "wezterm"}

COMMAND_DESTROYS = re.compile(
    r"(^|[\s;&|(`])(rm|rmdir|unlink|shred|srm|dd|mkfs\S*|truncate)\s|\bdiskutil\s+\w*erase|"
    r"\bfind\b.*\s-delete\b|\bgit\s+(reset\s+--hard|clean\b|push\b.*(\s-f\b|--force))|"
    r"\bdrop\s+(table|database)\b", re.I)
COMMAND_SETS = re.compile(
    r"(^|[\s;&|(`])(sudo|defaults\s+(write|delete)|launchctl|networksetup|systemsetup|scutil|"
    r"csrutil|spctl|tccutil|pmset|shutdown|reboot|halt)\b", re.I)

# Controls in the settings app that change a setting as they are clicked. Its
# sidebar is made of buttons too, so those in a list are told apart by place.
SETTING_CONTROLS = {"check box", "switch", "radio button", "slider", "incrementor", "menu item",
                    "button", "toggle", "stepper"}
MOVES = re.compile(r"^(go )?(back|forward)$|^search$|^close$|^cancel$|^help$|(…|\.\.\.)$", re.I)
POWER = re.compile(r"^(shut down|restart|log out\b.*)(…|\.\.\.)?$", re.I)

SECRETS = Verdict(REFUSE, "it would open or reveal something that may hold secrets")
DESTROYS = Verdict(REFUSE, "it could destroy something")
PICTURE = Verdict(ASK, "it would open a picture")
SETTING = Verdict(ASK, "it would change this computer's settings")


def _short(text: str, words: int) -> bool:
    return len(text.split()) <= words


def judge_window(app: str, title: str) -> Optional[Verdict]:
    """Whether a window may be looked at, from its app and its title.

    A title counts when its first part is a file's name ("notes.env — Edited").
    A page whose title only mentions one is an article about it.
    """
    app = app.strip().lower()
    if app in SECRET_APPS:
        return SECRETS
    name = re.split(r"\s[\u2014\u2013|\u2022-]\s", title.strip())[0]
    if _short(name, 4):
        if SECRET_FILE.search(name):
            return SECRETS
        if IMAGE_FILE.search(name):
            return PICTURE
    return PICTURE if app in IMAGE_APPS else None


def _judge_text(text: str, role: str, app: str) -> Optional[Verdict]:
    """Text about to be typed. Prose is never judged, only commands and places."""
    if app in TERMINALS:
        if COMMAND_DESTROYS.search(text + " "):
            return DESTROYS
        if SECRET_FILE.search(text):
            return SECRETS
        if COMMAND_SETS.search(text):
            return SETTING
        return PICTURE if IMAGE_FILE.search(text) else None
    place = text.strip()
    if role == "text area" or "\n" in place or not (
            _short(place, 1) or re.match(r"(/|~|file:|https?:)", place, re.I)):
        return None
    if SECRET_FILE.search(place):
        return SECRETS
    return PICTURE if IMAGE_FILE.search(place) else None


def _judge_click(element: Any, app: str) -> Optional[Verdict]:
    label, role = element.label, element.role
    # A link is often a headline. It is a command only when it is short and
    # starts with the word: "Delete", not "Why I removed my smart lock".
    command = DESTRUCTIVE.match(label.strip()) and _short(label, 5) if role == "link" \
        else DESTRUCTIVE.search(label)
    if command and not HARMLESS.search(label):
        return DESTROYS
    if _short(label, 8):
        if REVEALS.search(label) or SECRET_FILE.search(label):
            return SECRETS
        if IMAGE_FILE.search(label):
            return PICTURE
    if POWER.match(label) and role in ("menu item", "button"):
        return SETTING
    if app in SETTINGS_APPS and role in SETTING_CONTROLS and not element.in_list \
            and not MOVES.search(label):
        return SETTING
    return None


def judge(action: Dict[str, Any], screen: Any, app: str = "") -> Optional[Verdict]:
    """None to go ahead, or why the action is refused or asked about."""
    app = app.strip().lower()
    kind = action["action"]
    element = screen.elements[action["id"] - 1] if action.get("id") else None
    if kind == "click_at":
        # A point in a picture has no name to judge by.
        return Verdict(ASK, "nothing says what is at that point")
    if kind == "click":
        return _judge_click(element, app)
    if kind == "type":
        found = _judge_text(action["text"], element.role, app)
        if found is None and app in SETTINGS_APPS and element.role != "search field":
            return SETTING
        return found
    if kind != "key":
        return None
    key, in_text = action["key"], element is not None and element.takes_text
    if key in ("delete", "backspace", "forward_delete"):
        # In a field it edits text. Anywhere else it deletes what is selected.
        return None if in_text else DESTROYS
    if key in ("return", "enter", "space"):
        if in_text:
            # "Type the name to delete it", then Return.
            if key != "space" and element.role != "text area" \
                    and DESTRUCTIVE.search(element.label):
                return DESTROYS
            return SETTING if key != "space" and app in SETTINGS_APPS \
                and element.role != "search field" else None
        if element is not None:
            return _judge_click(element, app)
        # It presses whichever button has the focus, and which one is not known.
        if any(e.role == "button" and e.enabled and _judge_click(e, app) == DESTROYS
               for e in screen.elements):
            return DESTROYS
        return SETTING if app in SETTINGS_APPS else None
    return None
