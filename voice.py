"""Optional browser-based voice helpers for the Streamlit app.

Everything runs in the browser (speechSynthesis / SpeechRecognition); there is no
server-side audio and no API key. If the browser lacks either feature, the
control is hidden and typing works as before.
"""

import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

_dictation = components.declare_component(
    "dictation", path=str(Path(__file__).parent / "voice_component")
)


def _js_string(text: str) -> str:
    # Question text is LLM output and ends up inside an iframe script, so emit
    # it only as an inert JS string literal.
    return (
        json.dumps(text)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def speak_button(text: str) -> None:
    """A speaker button that reads `text` aloud; hidden if unsupported."""
    components.html(
        f"""
<button id="b" type="button" title="Read the question aloud"
  style="display:none;padding:4px 10px;border:1px solid #bbb;border-radius:6px;
         background:#fff;cursor:pointer;font-size:16px">🔊</button>
<script>
  const text = {_js_string(text)};
  const b = document.getElementById("b");
  if ("speechSynthesis" in window && "SpeechSynthesisUtterance" in window) {{
    b.style.display = "inline-block";
    b.addEventListener("click", () => {{
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }});
  }}
</script>
""",
        height=42,
    )


def dictation(answer_key: str) -> None:
    """Dictation control. Appends the transcript to st.session_state[answer_key].

    Must be called before the text area with that key is created, and the text
    area must not be inside a form (a form hides uncommitted typing from the
    server, so appending would drop it).
    """
    value: Any = _dictation(key=f"{answer_key}_dictation", default=None)
    if not isinstance(value, dict):
        return
    if value.get("supported") is False:
        st.caption("Voice input needs Chrome or Edge.")
        return
    seen_key = f"{answer_key}_dictation_seen"
    transcript_id = value.get("id")
    text = value.get("text")
    if transcript_id and text and st.session_state.get(seen_key) != transcript_id:
        st.session_state[seen_key] = transcript_id
        current = str(st.session_state.get(answer_key, "")).rstrip()
        st.session_state[answer_key] = f"{current} {text}".strip()
