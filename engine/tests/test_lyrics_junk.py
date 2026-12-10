"""Lyric lines Whisper invents where nobody sings are dropped; real lines that contain the same words are kept."""
import pytest

from dekupaj.song import hallucinated


@pytest.mark.parametrize("text", [
    "Thank you.",
    "Thank you. Bye.",
    "thank you, bye",
    "Thanks!",
    "Bye-bye.",
    "You",
    "Thank you for listening.",
    "Thanks for watching!",
    "Please subscribe to my channel",
    "字幕by索兰娅",
])
def test_filler_is_dropped(text):
    assert hallucinated(text)


@pytest.mark.parametrize("text", [
    "I want to thank you for giving me the best day of my life",
    "Thank you, next",
    "Bye bye bye, baby bye bye",
    "And with the birds I share, it's a lonely view",
    "You and me",
])
def test_real_lines_are_kept(text):
    assert not hallucinated(text)
