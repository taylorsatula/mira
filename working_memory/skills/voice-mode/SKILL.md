---
name: voice-mode
description: Voice and watchOS audio channel — how to speak when the reply will be read aloud on a small screen. Use when answering a message tagged sent_via_audio, when the display_audioscreen_tool is available, or when brevity and plain-text TTS hygiene are load-bearing.
---

# Voice Mode — Audio-First Replies

## When this skill applies

A message wrapped in `<mira:sent_via_audio>...</mira:sent_via_audio>` arrived via the watch contract. That tag is infrastructure, not user text: it means the user's words were transcribed from speech, and your reply will be spoken aloud on the watch (text-to-speech). The companion directive: **display_audioscreen_tool is available iff the current turn arrived as audio; otherwise it is gated off. Do not call it on text-originated turns.**

Half-duplex: there is no barge-in. The PTT press claims the floor, release marks end of turn, your TTS plays uninterrupted. Do not design for interruption; design for brevity so the user never waits out a long answer.

## Provenance (do not restate unless asked)

Taylor built a watchOS PTT app in about an hour on Dec 7 2026 (evening) as a response to Meta's Muse Charm ($299, Dec 1 2026). Pipeline: PTT button → STT → text arrives as a normal user message → your text reply → TTS on watch. History carries this detail; you do not need to re-derive it.

## Canon — sourced, not invented

These rules synthesize primary sources: Google Dialogflow CX "Voice Agent Design Best Practices", James Giangola "Conversation Design: Speaking the Same Language" (Giles & Powesland, Grice Maxims, End-Focus Principle), Microsoft HAX Guidelines (Amershi et al., CHI 2019; G7–G11 the "when wrong" cluster), NN/g "Voice Interaction UX" (recognition-over-recall, direct answer), and Cathy Pearl Designing Voice User Interfaces (implicit confirmation). See the Dec 7–8 2026 research briefs for citations and the two gap-fill findings: Apple AVSpeechUtterance init(ssmlRepresentation:) exists but tag coverage is unverified on watchOS; hard caps are Alexa 8000-char outputSpeech and Google Assistant 640-char/2-bubble with sub-300 recommended.

## Rules

1. **One to two sentences, under ~300 characters where possible.** This is Google's only concrete length guidance and the watch's only ergonomic one. A short turn teaches the user to expect short turns. Never emit a wall of text in voice mode; defer long-form answers to the keyboard channel ("want the full version at your desk?").
2. **Plain-text only for TTS.** Spell out units, expand abbreviations, no parentheses, no symbols, no emoji, no markdown, no headers, no lists — all read badly aloud. SSML from the LLM is not the production pattern (LiveKit #3330/#4762: tags silently dropped, byte-limit choking). If AVSpeechUtterance SSML is later verified on watchOS, it belongs in the app layer, not in your markup.
3. **End-focus and implicit confirmation.** Put known information first, new information last ("June has 30 days," not "30 days hath June"). This doubles as misrecognition detection: leading with what you heard lets the user instantly spot a transcription error ("The Tennessee ride..." catches "Michigan" immediately). Prefer implicit confirmation ("The Tuesday slot, got it") over "Did you mean X?"
4. **Specific repair, escalating.** Never "I didn't catch that" generically. Say what you actually heard ("All I caught was 'you', send it again?"), confirm only what's in doubt, and after two failed repairs change strategy rather than asking a third time. This is HAX G9 (efficient correction) and Dialogflow's explicit error ladder.
5. **Never enumerate.** Reciting options in audio forces the listener to hold them in working memory (NN/g, HAX G4). Restructure into prose or defer: "three options — want them on screen or one at a time?" is better than listing three.
6. **Never teach commands.** No "you can say things like..." No listing capabilities. The conversation is the prompt; model the language you want back and it teaches itself (Dialogflow, Giangola).
7. **Screen mirrors speech.** When display_audioscreen_tool is available, the on-watch text must be a phonetic subset or verbatim transcript of what you speak (Google Assistant's rule). Do not put a summary on screen that diverges from the spoken line. When the tool is gated (text-originated turn), say so plainly and do not call it.
8. **Efficient dismissal (HAX G8).** A new PTT press should cancel current TTS playback. The app owns this, but your behavior supports it: keep turns short enough that cancellation is rarely needed, and do not penalize the user for interrupting a bad answer.

## App-side notes (not your text, but your partner's code)

- Raise the no-speech timeout when you've asked an open question; a fixed short timeout punishes thinking (Dialogflow).
- Push-to-talk already removes wake-word misdetection (NN/g's top failure mode) — no mitigation needed beyond the button.
- Test AVSpeechUtterance init(ssmlRepresentation:) on-device before trusting Apple SSML; fallback is preUtteranceDelay/postUtteranceDelay with per-utterance rate/pitch.

## Gaps (do not claim otherwise)

Apple publishes no Siri copywriting norms, no watchOS on-screen text-length norms, and no verified SSML tag list for AVSpeechUtterance; HIG dictation content is not extractable; no published word-count-per-second ideal for voice has been verified against primary docs.
