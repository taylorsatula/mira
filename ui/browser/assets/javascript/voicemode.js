/*
  Voicemode page controller. Push-to-talk: hold the button (or Space/Enter
  while it is focused) to record, release to run one turn — transcribe,
  POST /v1/api/chat, synthesize — and play the reply. No transcript is
  rendered anywhere; the state label is the whole feedback surface.
*/
document.addEventListener('DOMContentLoaded', () => {
	const miraAPI = new MiraAPIClient();

	// Auth loss: '/' re-mints the single-user session.
	miraAPI.auth.onAuthChange((event) => {
		if (event.type === 'logout') {
			window.location.href = '/';
		}
	});

	const button = document.getElementById('voice-button');
	const stateEl = document.getElementById('voice-state');
	const errorEl = document.getElementById('voice-error');

	const STATE_LABELS = {
		idle: 'Idle',
		listening: 'Listening…',
		thinking: 'Thinking…',
		speaking: 'Speaking…'
	};

	let state = 'idle';
	let recorder = null;
	let chunks = [];
	let stream = null;
	let audio = null;
	let startInFlight = false;
	let releaseRequested = false;

	function setState(next) {
		state = next;
		stateEl.textContent = STATE_LABELS[next];
		button.dataset.state = next;
		button.setAttribute('aria-pressed', next === 'listening' ? 'true' : 'false');
		button.disabled = next === 'thinking' || next === 'speaking';
	}

	function showError(message) {
		errorEl.textContent = message;
		errorEl.hidden = false;
	}

	function clearError() {
		errorEl.hidden = true;
		errorEl.textContent = '';
	}

	function pickMimeType() {
		const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
		for (const candidate of candidates) {
			if (window.MediaRecorder && MediaRecorder.isTypeSupported(candidate)) return candidate;
		}
		return '';
	}

	function stopStream() {
		if (stream) {
			for (const track of stream.getTracks()) track.stop();
			stream = null;
		}
	}

	async function startListening() {
		if (state !== 'idle' || startInFlight) return;
		startInFlight = true;
		clearError();
		try {
			stream = await navigator.mediaDevices.getUserMedia({ audio: true });
		} catch (error) {
			startInFlight = false;
			showError('Microphone access was denied or is unavailable.');
			return;
		}
		startInFlight = false;
		// The button was released while the permission prompt was open.
		if (releaseRequested) {
			releaseRequested = false;
			stopStream();
			return;
		}
		chunks = [];
		const mimeType = pickMimeType();
		try {
			recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
		} catch (error) {
			stopStream();
			showError('This browser cannot record audio.');
			return;
		}
		recorder.addEventListener('dataavailable', (event) => {
			if (event.data && event.data.size) chunks.push(event.data);
		});
		recorder.addEventListener('stop', onRecordingStopped, { once: true });
		recorder.start();
		setState('listening');
	}

	function stopListening() {
		if (startInFlight) {
			releaseRequested = true;
			return;
		}
		if (state !== 'listening' || !recorder) return;
		recorder.stop();
		stopStream();
		setState('thinking');
	}

	async function onRecordingStopped() {
		const type = (recorder && recorder.mimeType) || 'audio/webm';
		const blob = new Blob(chunks, { type });
		chunks = [];
		recorder = null;
		if (!blob.size) {
			setState('idle');
			showError("Didn't catch any audio — hold the button a little longer.");
			return;
		}
		try {
			const audioBase64 = await blobToBase64(blob);
			const transcription = await miraAPI._httpRequest('/v1/api/voice/transcribe', {
				method: 'POST',
				body: JSON.stringify({ audio: audioBase64, audio_type: type.split(';')[0] })
			});
			const text = (transcription.text || '').trim();
			if (!text) {
				setState('idle');
				showError("Didn't catch that — try again.");
				return;
			}
			const chat = await miraAPI._httpRequest('/v1/api/chat', {
				method: 'POST',
				body: JSON.stringify({ message: text })
			});
			const reply = (chat.response || '').trim();
			if (!reply) {
				setState('idle');
				showError('MIRA returned an empty reply.');
				return;
			}
			const speech = await miraAPI._httpRequest('/v1/api/voice/synthesize', {
				method: 'POST',
				body: JSON.stringify({ text: reply })
			});
			await playWav(speech.audio);
		} catch (error) {
			setState('idle');
			showError((error && error.message) || 'Something went wrong.');
		}
	}

	function blobToBase64(blob) {
		return new Promise((resolve, reject) => {
			const reader = new FileReader();
			reader.onload = () => {
				const result = String(reader.result || '');
				const comma = result.indexOf(',');
				resolve(comma === -1 ? result : result.slice(comma + 1));
			};
			reader.onerror = () => reject(new Error('Could not read the recording.'));
			reader.readAsDataURL(blob);
		});
	}

	async function playWav(base64) {
		const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
		const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
		setState('speaking');
		audio = new Audio(url);
		try {
			await audio.play();
		} catch (error) {
			URL.revokeObjectURL(url);
			audio = null;
			setState('idle');
			showError('The reply could not be played.');
			return;
		}
		audio.addEventListener('ended', () => {
			URL.revokeObjectURL(url);
			audio = null;
			setState('idle');
		}, { once: true });
	}

	button.addEventListener('pointerdown', (event) => {
		event.preventDefault();
		if (button.setPointerCapture) {
			try {
				button.setPointerCapture(event.pointerId);
			} catch (error) {
				// Capture is an enhancement; the release handlers below still fire.
			}
		}
		startListening();
	});
	const release = () => stopListening();
	button.addEventListener('pointerup', release);
	button.addEventListener('pointercancel', release);
	button.addEventListener('lostpointercapture', release);
	button.addEventListener('keydown', (event) => {
		if ((event.code === 'Space' || event.code === 'Enter') && !event.repeat) {
			event.preventDefault();
			startListening();
		}
	});
	button.addEventListener('keyup', (event) => {
		if (event.code === 'Space' || event.code === 'Enter') {
			event.preventDefault();
			stopListening();
		}
	});
	button.addEventListener('contextmenu', (event) => event.preventDefault());
});
