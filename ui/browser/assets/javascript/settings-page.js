/*
  Settings hub controller: the six hash tabs (#profile, #general, #credentials,
  #tools, #automations, #developer) over a `pageLoaders` registry — a tab's
  loader runs again on every navigate to that tab. #general has no loader; its
  Appearance select and Edit Memories button bind once at DOMContentLoaded.
  Adding a tab is a nav link, a .page-section, and a pageLoaders entry when the
  tab fetches anything.
*/
document.addEventListener('DOMContentLoaded', () => {
	const defaultHash = '#profile';
	const navLinks = document.querySelectorAll('.page-tab');

	// Registry of page loaders - add new lazy-loaded pages here
	const pageLoaders = {};

	const showPage = (hash) => {
		document.querySelectorAll('.page-section').forEach(page => {
			page.classList.remove('active');
		});

		navLinks.forEach(link => {
			link.classList.toggle('active', link.getAttribute('href') === hash);
		});

		const target = document.querySelector(hash);
		if (target) {
			target.classList.add('active');
		}
	};

	// Unified navigation: shows page AND triggers content loader if registered
	const navigateToPage = (hash) => {
		const validHash = document.querySelector(hash) ? hash : defaultHash;
		showPage(validHash);
		if (pageLoaders[validHash]) {
			pageLoaders[validHash]();
		}
	};

	navLinks.forEach(link => {
		link.addEventListener('click', (event) => {
			event.preventDefault();
			const hash = link.getAttribute('href') || defaultHash;
			window.history.pushState(null, null, hash);
			navigateToPage(hash);
		});
	});

	window.addEventListener('popstate', () => {
		const hash = window.location.hash || defaultHash;
		navigateToPage(hash);
	});

	const miraAPI = new MiraAPIClient();

	// Auth loss: '/' re-mints the single-user session.
	miraAPI.auth.onAuthChange((event) => {
		if (event.type === 'logout') {
			window.location.href = '/';
		}
	});

	const toolConfigManager = new ToolConfigManager(miraAPI);
	pageLoaders['#tools'] = async () => {
		await toolConfigManager.renderToolsPage(document.getElementById('tools-list'));
	};

	// ---- Trigger Rules (Automations) ----

	// Trigger specs published by GET /v1/api/triggers/rules: [{trigger_id, filterable_fields}].
	let triggerSpecs = [];

	function renderTriggerSelects() {
		const triggerSelect = document.getElementById('rule-trigger');
		const selectedTrigger = triggerSelect.value;
		triggerSelect.innerHTML = triggerSpecs.map(spec =>
			`<option value="${escapeHtml(spec.trigger_id)}">${escapeHtml(spec.trigger_id)}</option>`
		).join('');
		if (triggerSpecs.some(spec => spec.trigger_id === selectedTrigger)) {
			triggerSelect.value = selectedTrigger;
		}
		renderFieldSelect();
	}

	function renderFieldSelect() {
		const triggerId = document.getElementById('rule-trigger').value;
		const fieldSelect = document.getElementById('rule-field');
		const spec = triggerSpecs.find(s => s.trigger_id === triggerId);
		const fields = spec ? spec.filterable_fields : [];
		fieldSelect.innerHTML = fields.map(field =>
			`<option value="${escapeHtml(field)}">${escapeHtml(field)}</option>`
		).join('');
		document.getElementById('add-rule-btn').disabled = fields.length === 0;
	}

	document.getElementById('rule-trigger').addEventListener('change', renderFieldSelect);

	async function loadTriggerRules() {
		const list = document.getElementById('trigger-rules-list');

		try {
			const response = await miraAPI._httpRequest('/v1/api/triggers/rules');
			triggerSpecs = response.triggers;
			renderTriggerSelects();
			const rules = response.rules;

			if (rules.length === 0) {
				list.innerHTML = '<p style="color: var(--text-inline-dim);">No rules configured. Add one above to start automating.</p>';
				return;
			}

			list.innerHTML = rules.map(rule => {
				const promptPreview = rule.prompt
					? `<div class="rule-prompt-preview" style="margin-top: 4px; color: var(--text-inline-muted); font-size: 12px; max-height: 40px; overflow: hidden; text-overflow: ellipsis; cursor: pointer;" title="Click to edit">${escapeHtml(rule.prompt.substring(0, 120))}${rule.prompt.length > 120 ? '...' : ''}</div>`
					: `<div class="rule-prompt-preview" style="margin-top: 4px; color: var(--text-inline-muted); font-size: 12px; font-style: italic; cursor: pointer;" title="Click to add prompt">No prompt (uses default)</div>`;
				return `
				<div class="token-item" data-rule-id="${rule.id}" style="display: flex; align-items: flex-start; gap: 12px;">
					<div class="token-info" style="flex: 1;">
						<span class="token-name" style="color: ${rule.enabled ? '#0f0' : '#666'};">
							${escapeHtml(rule.field.toUpperCase())} matches <code style="color: #0bf;">${escapeHtml(rule.pattern)}</code>
						</span>
						<span class="token-meta">${escapeHtml(rule.trigger_id)} · ${rule.enabled ? 'active' : 'disabled'}</span>
						${promptPreview}
						<div class="rule-prompt-editor" style="display: none; margin-top: 8px;">
							<textarea class="rule-prompt-textarea" rows="6" style="width: 100%; resize: vertical; font-size: 12px;">${rule.prompt ? escapeHtml(rule.prompt) : ''}</textarea>
							<div style="margin-top: 6px; display: flex; gap: 8px;">
								<button class="btn btn-primary btn-sm save-prompt-btn" data-rule-id="${rule.id}">Save</button>
								<button class="btn btn-ghost btn-sm cancel-prompt-btn">Cancel</button>
								${rule.prompt ? `<button class="btn btn-danger btn-sm clear-prompt-btn" data-rule-id="${rule.id}">Clear</button>` : ''}
							</div>
						</div>
					</div>
					<div style="display: flex; flex-direction: column; gap: 4px; padding-top: 2px;">
						<button class="btn btn-sm toggle-rule-btn" data-rule-id="${rule.id}" data-enabled="${rule.enabled}">
							${rule.enabled ? 'Disable' : 'Enable'}
						</button>
						<button class="btn btn-danger btn-sm delete-rule-btn" data-rule-id="${rule.id}">Delete</button>
					</div>
				</div>`;
			}).join('');

			// Wire prompt edit (click preview to expand editor)
			list.querySelectorAll('.rule-prompt-preview').forEach(preview => {
				preview.addEventListener('click', () => {
					const item = preview.closest('.token-item');
					preview.style.display = 'none';
					item.querySelector('.rule-prompt-editor').style.display = 'block';
					item.querySelector('.rule-prompt-textarea').focus();
				});
			});

			// Wire save prompt
			list.querySelectorAll('.save-prompt-btn').forEach(btn => {
				btn.addEventListener('click', async () => {
					const ruleId = btn.dataset.ruleId;
					const editor = btn.closest('.rule-prompt-editor');
					const newPrompt = editor.querySelector('.rule-prompt-textarea').value.trim();
					try {
						await miraAPI._httpRequest(`/v1/api/triggers/rules/${ruleId}`, {
							method: 'PUT',
							body: JSON.stringify({ prompt: newPrompt || null }),
						});
						loadTriggerRules();
					} catch (err) {
						alert(`Failed to save prompt: ${err.message}`);
					}
				});
			});

			// Wire cancel prompt edit
			list.querySelectorAll('.cancel-prompt-btn').forEach(btn => {
				btn.addEventListener('click', () => {
					const item = btn.closest('.token-item');
					item.querySelector('.rule-prompt-editor').style.display = 'none';
					item.querySelector('.rule-prompt-preview').style.display = '';
				});
			});

			// Wire clear prompt
			list.querySelectorAll('.clear-prompt-btn').forEach(btn => {
				btn.addEventListener('click', async () => {
					const ruleId = btn.dataset.ruleId;
					try {
						await miraAPI._httpRequest(`/v1/api/triggers/rules/${ruleId}`, {
							method: 'PUT',
							body: JSON.stringify({ prompt: null }),
						});
						loadTriggerRules();
					} catch (err) {
						alert(`Failed to clear prompt: ${err.message}`);
					}
				});
			});

			// Wire toggle buttons
			list.querySelectorAll('.toggle-rule-btn').forEach(btn => {
				btn.addEventListener('click', async () => {
					const ruleId = btn.dataset.ruleId;
					const currentlyEnabled = btn.dataset.enabled === 'true';
					try {
						await miraAPI._httpRequest(`/v1/api/triggers/rules/${ruleId}`, {
							method: 'PUT',
							body: JSON.stringify({ enabled: !currentlyEnabled }),
						});
						loadTriggerRules();
					} catch (err) {
						alert(`Failed to update rule: ${err.message}`);
					}
				});
			});

			// Wire delete buttons
			list.querySelectorAll('.delete-rule-btn').forEach(btn => {
				btn.addEventListener('click', async () => {
					const ruleId = btn.dataset.ruleId;
					if (!confirm('Delete this rule?')) return;
					try {
						await miraAPI._httpRequest(`/v1/api/triggers/rules/${ruleId}`, {
							method: 'DELETE',
						});
						loadTriggerRules();
					} catch (err) {
						alert(`Failed to delete rule: ${err.message}`);
					}
				});
			});
		} catch (e) {
			console.error('Error loading trigger rules:', e);
			list.innerHTML = `<p style="color: #f66;">Error loading rules: ${escapeHtml(e.message)}</p>`;
		}
	}

	function escapeHtml(str) {
		const div = document.createElement('div');
		div.textContent = str;
		return div.innerHTML;
	}

	// Add rule button. Pattern validity is judged by the server (Python regex).
	const addRuleBtn = document.getElementById('add-rule-btn');
	addRuleBtn.addEventListener('click', async () => {
		const triggerId = document.getElementById('rule-trigger').value;
		const field = document.getElementById('rule-field').value;
		const patternInput = document.getElementById('rule-pattern');
		const promptInput = document.getElementById('rule-prompt');
		const pattern = patternInput.value.trim();
		const prompt = promptInput.value.trim();
		const status = document.getElementById('rule-add-status');

		if (!pattern) {
			status.textContent = 'Pattern is required';
			status.style.color = '#f66';
			return;
		}

		try {
			await miraAPI._httpRequest('/v1/api/triggers/rules', {
				method: 'POST',
				body: JSON.stringify({
					trigger_id: triggerId,
					field,
					pattern,
					...(prompt ? { prompt } : {}),
				}),
			});

			patternInput.value = '';
			promptInput.value = '';
			status.textContent = 'Rule added';
			status.style.color = '#0f0';
			setTimeout(() => { status.textContent = ''; }, 2000);
			loadTriggerRules();
		} catch (err) {
			status.textContent = `Error: ${err.message}`;
			status.style.color = '#f66';
		}
	});

	async function loadTriggerConflicts() {
		const list = document.getElementById('trigger-conflicts-list');

		try {
			const response = await miraAPI._httpRequest('/v1/api/triggers/conflicts');
			const conflicts = response.conflicts;

			if (conflicts.length === 0) {
				list.innerHTML = '<p style="color: var(--text-inline-dim);">No conflicts.</p>';
				return;
			}

			list.innerHTML = conflicts.map(c => `
				<div style="padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.05);">
					<span style="color: #f66; font-size: 13px;">${escapeHtml(c.summary)}</span>
					<span style="color: var(--text-inline-muted); font-size: 11px; margin-left: 8px;">${escapeHtml(c.updated_at)}</span>
				</div>
			`).join('');
		} catch (e) {
			console.error('Error loading trigger conflicts:', e);
			list.innerHTML = `<p style="color: #f66;">Error loading conflicts: ${escapeHtml(e.message)}</p>`;
		}
	}

	// Register automations page loader
	pageLoaders['#automations'] = () => { loadTriggerRules(); loadTriggerConflicts(); };

	// HTTP Credential Management
	async function loadCredentials() {
		const list = document.getElementById('credentials-list');

		try {
			const response = await miraAPI.actions.executeAction('user', 'list_http_credentials', {});
			const creds = response.credentials;

			if (creds.length === 0) {
				list.innerHTML = '<p style="color: var(--text-inline-dim);">No credentials stored yet.</p>';
				return;
			}

			list.innerHTML = creds.map(cred => `
				<div class="token-item">
					<div class="token-info">
						<span class="token-name">${escapeHtml(cred.name)}</span>
						<span class="token-meta">Added ${cred.created_at ? new Date(cred.created_at).toLocaleDateString() : 'recently'}</span>
						<span class="token-meta">Allowed: ${escapeHtml((cred.allowed_domains || []).join(', ') || 'none')}</span>
					</div>
					<button class="btn btn-danger btn-sm" data-cred-name="${escapeHtml(cred.name)}">Delete</button>
				</div>
			`).join('');

			// Wire up delete buttons
			list.querySelectorAll('.btn-danger').forEach(btn => {
				btn.addEventListener('click', async (e) => {
					const name = e.target.dataset.credName;
					if (!confirm(`Delete credential "${name}"?`)) return;

					try {
						await miraAPI.actions.executeAction('user', 'delete_http_credential', { name });
						loadCredentials();
					} catch (err) {
						alert(`Failed to delete: ${err.message}`);
					}
				});
			});
		} catch (e) {
			console.error('Error loading credentials:', e);
			list.innerHTML = '<p style="color: #f66;">Error loading credentials</p>';
		}
	}

	// Add credential button handler
	const addCredBtn = document.getElementById('add-cred-btn');
	if (addCredBtn) {
		addCredBtn.addEventListener('click', async () => {
			const nameInput = document.getElementById('new-cred-name');
			const valueInput = document.getElementById('new-cred-value');
			const domainsInput = document.getElementById('new-cred-domains');

			const name = nameInput.value.trim();
			const value = valueInput.value;
			const allowed_domains = domainsInput.value
				.split(',')
				.map(domain => domain.trim())
				.filter(Boolean);

			if (!name || !value || allowed_domains.length === 0) {
				alert('Please enter a name, value, and at least one allowed domain');
				return;
			}

			// Disable button during save
			addCredBtn.disabled = true;
			addCredBtn.textContent = 'Saving...';

			try {
				await miraAPI.actions.executeAction('user', 'store_http_credential', { name, value, allowed_domains });
				nameInput.value = '';
				valueInput.value = '';
				domainsInput.value = '';
				loadCredentials();
				// Brief success feedback
				addCredBtn.textContent = 'Saved!';
				setTimeout(() => {
					addCredBtn.textContent = 'Add';
					addCredBtn.disabled = false;
				}, 1500);
			} catch (e) {
				alert(`Failed to store credential: ${e.message}`);
				addCredBtn.textContent = 'Add';
				addCredBtn.disabled = false;
			}
		});
	}

	// Register credentials page loader
	pageLoaders['#credentials'] = loadCredentials;

	// Profile Management
	async function loadProfile() {
		const firstNameInput = document.getElementById('profile-first-name');
		const lastNameInput = document.getElementById('profile-last-name');
		const timezoneSelect = document.getElementById('profile-timezone');
		const statusSpan = document.getElementById('profile-status');

		try {
			const response = await miraAPI.actions.executeAction('user', 'get_profile', {});

			if (response.profile) {
				if (firstNameInput) firstNameInput.value = response.profile.first_name || '';
				if (lastNameInput) lastNameInput.value = response.profile.last_name || '';
				if (timezoneSelect && response.profile.timezone) {
					timezoneSelect.value = response.profile.timezone;
				}
				if (response.profile.temperature_unit) {
					const tempUnitSelect = document.getElementById('profile-temperature-unit');
					if (tempUnitSelect) tempUnitSelect.value = response.profile.temperature_unit;
				}
			}
		} catch (e) {
			console.error('Error loading profile:', e);
			if (statusSpan) {
				statusSpan.textContent = 'Error loading profile';
				statusSpan.style.color = '#f66';
			}
		}
	}

	// Save profile button handler
	const saveProfileBtn = document.getElementById('save-profile-btn');
	if (saveProfileBtn) {
		saveProfileBtn.addEventListener('click', async () => {
			const firstNameInput = document.getElementById('profile-first-name');
			const lastNameInput = document.getElementById('profile-last-name');
			const timezoneSelect = document.getElementById('profile-timezone');
			const statusSpan = document.getElementById('profile-status');

			// Build data object with only non-empty values
			const data = {};
			if (firstNameInput?.value.trim()) data.first_name = firstNameInput.value.trim();
			if (lastNameInput?.value.trim()) data.last_name = lastNameInput.value.trim();
			if (timezoneSelect?.value) data.timezone = timezoneSelect.value;
			const tempUnitSelect = document.getElementById('profile-temperature-unit');
			if (tempUnitSelect?.value) data.temperature_unit = tempUnitSelect.value;

			if (Object.keys(data).length === 0) {
				if (statusSpan) {
					statusSpan.textContent = 'Please fill in at least one field';
					statusSpan.style.color = '#f66';
				}
				return;
			}

			// Disable button during save
			saveProfileBtn.disabled = true;
			saveProfileBtn.textContent = 'Saving...';

			try {
				await miraAPI.actions.executeAction('user', 'update_profile', data);

				if (statusSpan) {
					statusSpan.textContent = 'Profile saved!';
					statusSpan.style.color = '#0f0';
					setTimeout(() => {
						statusSpan.textContent = '';
					}, 3000);
				}
			} catch (e) {
				console.error('Error saving profile:', e);
				if (statusSpan) {
					statusSpan.textContent = `Error: ${e.message}`;
					statusSpan.style.color = '#f66';
				}
			} finally {
				saveProfileBtn.disabled = false;
				saveProfileBtn.textContent = 'Save Profile';
			}
		});
	}

	// ============================================================
	// Portrait Management
	// ============================================================

	let currentPreviewId = null;

	async function loadPortrait() {
		const textEl = document.getElementById('portrait-text');
		const noPortraitEl = document.getElementById('portrait-no-portrait');
		const currentEl = document.getElementById('portrait-current');
		const refineForm = document.getElementById('portrait-refine-form');

		try {
			const response = await miraAPI.actions.executeAction('portrait', 'get', {});

			if (response.has_portrait && response.portrait) {
				textEl.textContent = response.portrait;
				if (noPortraitEl) noPortraitEl.style.display = 'none';
				if (currentEl) currentEl.style.display = '';
				if (refineForm) refineForm.style.display = '';
			} else {
				if (noPortraitEl) noPortraitEl.style.display = '';
				if (currentEl) currentEl.style.display = 'none';
				if (refineForm) refineForm.style.display = 'none';
			}
		} catch (e) {
			console.error('Error loading portrait:', e);
			textEl.textContent = 'Error loading portrait.';
		}

		hidePortraitPreview();
	}

	function showPortraitPreview(proposed, previewId) {
		const previewEl = document.getElementById('portrait-preview');
		const previewTextEl = document.getElementById('portrait-preview-text');
		const refineForm = document.getElementById('portrait-refine-form');
		if (!previewEl || !previewTextEl) return;

		currentPreviewId = previewId;
		previewTextEl.textContent = proposed;
		previewEl.style.display = '';
		if (refineForm) refineForm.style.display = 'none';
	}

	function hidePortraitPreview() {
		const previewEl = document.getElementById('portrait-preview');
		const refineForm = document.getElementById('portrait-refine-form');
		if (previewEl) previewEl.style.display = 'none';
		if (refineForm) refineForm.style.display = '';
		currentPreviewId = null;
	}

	function setPortraitStatus(msg, isError) {
		const statusEl = document.getElementById('portrait-status');
		if (!statusEl) return;
		statusEl.textContent = msg;
		statusEl.style.color = isError ? '#f66' : 'var(--text-inline-muted)';
		if (msg && !isError) {
			setTimeout(() => { statusEl.textContent = ''; }, 4000);
		}
	}

	// Refine button
	const refineBtn = document.getElementById('portrait-refine-btn');
	if (refineBtn) {
		refineBtn.addEventListener('click', async () => {
			const instructionsEl = document.getElementById('portrait-instructions');
			const instructions = instructionsEl?.value?.trim();
			if (!instructions) {
				setPortraitStatus('Please enter refinement instructions.', true);
				return;
			}

			refineBtn.disabled = true;
			refineBtn.textContent = 'Generating…';
			setPortraitStatus('Generating revised portrait…', false);

			try {
				const response = await miraAPI.actions.executeAction('portrait', 'refine', { instructions });
				showPortraitPreview(response.proposed, response.preview_id);
				instructionsEl.value = '';
				setPortraitStatus('', false);
			} catch (e) {
				console.error('Error refining portrait:', e);
				setPortraitStatus(e.message || 'Refinement failed.', true);
			} finally {
				refineBtn.disabled = false;
				refineBtn.textContent = 'Refine Portrait';
			}
		});
	}

	// Accept button
	const acceptBtn = document.getElementById('portrait-accept-btn');
	if (acceptBtn) {
		acceptBtn.addEventListener('click', async () => {
			if (!currentPreviewId) return;

			acceptBtn.disabled = true;
			acceptBtn.textContent = 'Saving…';

			try {
				await miraAPI.actions.executeAction('portrait', 'accept', { preview_id: currentPreviewId });

				// Update displayed portrait
				const previewTextEl = document.getElementById('portrait-preview-text');
				const textEl = document.getElementById('portrait-text');
				if (previewTextEl && textEl) textEl.textContent = previewTextEl.textContent;

				hidePortraitPreview();
				setPortraitStatus('Portrait updated!', false);
			} catch (e) {
				console.error('Error accepting portrait:', e);
				setPortraitStatus(e.message || 'Failed to accept.', true);
			} finally {
				acceptBtn.disabled = false;
				acceptBtn.textContent = 'Accept';
			}
		});
	}

	// Decline button
	const declineBtn = document.getElementById('portrait-decline-btn');
	if (declineBtn) {
		declineBtn.addEventListener('click', async () => {
			if (!currentPreviewId) return;

			declineBtn.disabled = true;

			try {
				await miraAPI.actions.executeAction('portrait', 'decline', { preview_id: currentPreviewId });
				hidePortraitPreview();
				setPortraitStatus('Revision discarded.', false);
			} catch (e) {
				console.error('Error declining preview:', e);
				setPortraitStatus(e.message || 'Failed to discard revision.', true);
			} finally {
				declineBtn.disabled = false;
			}
		});
	}

	// Redo button
	const redoBtn = document.getElementById('portrait-redo-btn');
	if (redoBtn) {
		redoBtn.addEventListener('click', async () => {
			// Discard the current preview server-side, then show the refine form.
			// An expired or consumed preview_id is a server no-op, so a failure here is real.
			if (currentPreviewId) {
				try {
					await miraAPI.actions.executeAction('portrait', 'decline', { preview_id: currentPreviewId });
				} catch (e) {
					console.error('Error declining preview:', e);
					setPortraitStatus(e.message || 'Failed to discard revision.', true);
					return;
				}
			}
			hidePortraitPreview();
			const instructionsEl = document.getElementById('portrait-instructions');
			if (instructionsEl) instructionsEl.focus();
		});
	}

	// ============================================================
	// LoRA (User Model) Management
	// ============================================================

	let currentLoraPreviewId = null;

	async function loadLora() {
		const textEl = document.getElementById('lora-text');
		const noModelEl = document.getElementById('lora-no-model');
		const currentEl = document.getElementById('lora-current');
		const refineForm = document.getElementById('lora-refine-form');

		try {
			const response = await miraAPI.actions.executeAction('lora', 'get', {});

			if (response.has_synthesis && response.xml) {
				textEl.textContent = response.xml;
				if (noModelEl) noModelEl.style.display = 'none';
				if (currentEl) currentEl.style.display = '';
				if (refineForm) refineForm.style.display = '';
			} else {
				if (noModelEl) noModelEl.style.display = '';
				if (currentEl) currentEl.style.display = 'none';
				if (refineForm) refineForm.style.display = 'none';
			}
		} catch (e) {
			console.error('Error loading user model:', e);
			textEl.textContent = 'Error loading user model.';
		}

		hideLoraPreview();
	}

	function showLoraPreview(proposed, previewId) {
		const previewEl = document.getElementById('lora-preview');
		const previewTextEl = document.getElementById('lora-preview-text');
		const refineForm = document.getElementById('lora-refine-form');
		if (!previewEl || !previewTextEl) return;

		currentLoraPreviewId = previewId;
		previewTextEl.textContent = proposed;
		previewEl.style.display = '';
		if (refineForm) refineForm.style.display = 'none';
	}

	function hideLoraPreview() {
		const previewEl = document.getElementById('lora-preview');
		const refineForm = document.getElementById('lora-refine-form');
		if (previewEl) previewEl.style.display = 'none';
		if (refineForm) refineForm.style.display = '';
		currentLoraPreviewId = null;
	}

	function setLoraStatus(msg, isError) {
		const statusEl = document.getElementById('lora-status');
		if (!statusEl) return;
		statusEl.textContent = msg;
		statusEl.style.color = isError ? '#f66' : 'var(--text-inline-muted)';
		if (msg && !isError) {
			setTimeout(() => { statusEl.textContent = ''; }, 4000);
		}
	}

	// LoRA Refine button
	const loraRefineBtn = document.getElementById('lora-refine-btn');
	if (loraRefineBtn) {
		loraRefineBtn.addEventListener('click', async () => {
			const instructionsEl = document.getElementById('lora-instructions');
			const instructions = instructionsEl?.value?.trim();
			if (!instructions) {
				setLoraStatus('Please enter refinement instructions.', true);
				return;
			}

			loraRefineBtn.disabled = true;
			loraRefineBtn.textContent = 'Generating…';
			setLoraStatus('Generating revised user model…', false);

			try {
				const response = await miraAPI.actions.executeAction('lora', 'refine', { instructions });
				showLoraPreview(response.proposed, response.preview_id);
				instructionsEl.value = '';
				setLoraStatus('', false);
			} catch (e) {
				console.error('Error refining user model:', e);
				setLoraStatus(e.message || 'Refinement failed.', true);
			} finally {
				loraRefineBtn.disabled = false;
				loraRefineBtn.textContent = 'Refine User Model';
			}
		});
	}

	// LoRA Accept button
	const loraAcceptBtn = document.getElementById('lora-accept-btn');
	if (loraAcceptBtn) {
		loraAcceptBtn.addEventListener('click', async () => {
			if (!currentLoraPreviewId) return;

			loraAcceptBtn.disabled = true;
			loraAcceptBtn.textContent = 'Saving…';

			try {
				await miraAPI.actions.executeAction('lora', 'accept', { preview_id: currentLoraPreviewId });

				// Update displayed model
				const previewTextEl = document.getElementById('lora-preview-text');
				const textEl = document.getElementById('lora-text');
				if (previewTextEl && textEl) textEl.textContent = previewTextEl.textContent;

				hideLoraPreview();
				setLoraStatus('User model updated!', false);
			} catch (e) {
				console.error('Error accepting user model:', e);
				setLoraStatus(e.message || 'Failed to accept.', true);
			} finally {
				loraAcceptBtn.disabled = false;
				loraAcceptBtn.textContent = 'Accept';
			}
		});
	}

	// LoRA Decline button
	const loraDeclineBtn = document.getElementById('lora-decline-btn');
	if (loraDeclineBtn) {
		loraDeclineBtn.addEventListener('click', async () => {
			if (!currentLoraPreviewId) return;

			loraDeclineBtn.disabled = true;

			try {
				await miraAPI.actions.executeAction('lora', 'decline', { preview_id: currentLoraPreviewId });
				hideLoraPreview();
				setLoraStatus('Revision discarded.', false);
			} catch (e) {
				console.error('Error declining preview:', e);
				setLoraStatus(e.message || 'Failed to discard revision.', true);
			} finally {
				loraDeclineBtn.disabled = false;
			}
		});
	}

	// LoRA Redo button
	const loraRedoBtn = document.getElementById('lora-redo-btn');
	if (loraRedoBtn) {
		loraRedoBtn.addEventListener('click', async () => {
			// Discard the current preview server-side, then show the refine form.
			// An expired or consumed preview_id is a server no-op, so a failure here is real.
			if (currentLoraPreviewId) {
				try {
					await miraAPI.actions.executeAction('lora', 'decline', { preview_id: currentLoraPreviewId });
				} catch (e) {
					console.error('Error declining preview:', e);
					setLoraStatus(e.message || 'Failed to discard revision.', true);
					return;
				}
			}
			hideLoraPreview();
			const instructionsEl = document.getElementById('lora-instructions');
			if (instructionsEl) instructionsEl.focus();
		});
	}

	// Register profile page loader
	pageLoaders['#profile'] = async () => {
		await loadProfile();
		await loadPortrait();
		await loadLora();
	};

	// API Token Management (GET/POST/DELETE /v1/auth/api-tokens)
	async function loadTokens() {
		const tokenList = document.getElementById('token-list');

		try {
			const response = await miraAPI._httpRequest('/v1/auth/api-tokens');
			const tokens = response.tokens;
			if (tokens.length === 0) {
				tokenList.innerHTML = '<p style="color: var(--text-inline-dim);">No API tokens created yet.</p>';
				return;
			}

			tokenList.innerHTML = tokens.map(token => {
				const createdStr = new Date(token.created_at).toLocaleDateString();
				const expiresStr = token.expires_at ? new Date(token.expires_at).toLocaleDateString() : 'Never';
				return `
					<div class="token-item">
						<div class="token-info">
							<span class="token-name">${escapeHtml(token.name)}</span>
							<span class="token-meta">Created ${createdStr} · Expires ${expiresStr}</span>
						</div>
						<button class="btn btn-danger btn-sm" data-token-id="${escapeHtml(token.id)}">Revoke</button>
					</div>
				`;
			}).join('');

			tokenList.querySelectorAll('.btn-danger').forEach(btn => {
				btn.addEventListener('click', async (e) => {
					const tokenId = e.target.dataset.tokenId;
					if (!confirm('Revoke this token? This cannot be undone.')) return;

					try {
						await miraAPI._httpRequest(`/v1/auth/api-tokens/${encodeURIComponent(tokenId)}`, {
							method: 'DELETE',
						});
						loadTokens();
					} catch (err) {
						console.error('Error revoking token:', err);
						alert(`Failed to revoke token: ${err.message}`);
					}
				});
			});
		} catch (e) {
			console.error('Error loading tokens:', e);
			tokenList.innerHTML = `<p style="color: #f66;">Error loading tokens: ${escapeHtml(e.message)}</p>`;
		}
	}

	// Create new token
	const expiresCheckbox = document.getElementById('new-token-expires');
	const daysInput = document.getElementById('new-token-days');
	const daysLabel = document.getElementById('new-token-days-label');

	if (expiresCheckbox) {
		expiresCheckbox.addEventListener('change', () => {
			const show = expiresCheckbox.checked;
			daysInput.style.display = show ? 'block' : 'none';
			daysLabel.style.display = show ? 'inline' : 'none';
		});
	}

	const createTokenBtn = document.getElementById('create-token-btn');
	if (createTokenBtn) createTokenBtn.addEventListener('click', async () => {
		const nameInput = document.getElementById('new-token-name');
		const newTokenDisplay = document.getElementById('new-token-display');
		const newTokenValue = document.getElementById('new-token-value');

		const name = nameInput.value.trim();
		const expires_in_days = expiresCheckbox.checked ? (parseInt(daysInput.value, 10) || 90) : null;

		if (!name) {
			alert('Please enter a token name');
			return;
		}

		try {
			const response = await miraAPI._httpRequest('/v1/auth/api-tokens', {
				method: 'POST',
				body: JSON.stringify({ name, expires_in_days }),
			});

			// The server returns the token value only in this response.
			newTokenValue.value = response.token;
			newTokenDisplay.style.display = 'block';

			nameInput.value = '';
			expiresCheckbox.checked = false;
			daysInput.value = '90';
			daysInput.style.display = 'none';
			daysLabel.style.display = 'none';

			loadTokens();

			setTimeout(() => {
				newTokenValue.value = '';
				newTokenDisplay.style.display = 'none';
			}, 60000);
		} catch (e) {
			console.error('Error creating token:', e);
			alert(`Error creating token: ${e.message}`);
		}
	});

	const copyTokenBtn = document.getElementById('copy-token-btn');
	if (copyTokenBtn) copyTokenBtn.addEventListener('click', async () => {
		const newTokenValue = document.getElementById('new-token-value');
		try {
			await navigator.clipboard.writeText(newTokenValue.value);
			copyTokenBtn.textContent = 'Copied!';
		} catch (err) {
			newTokenValue.select();
			copyTokenBtn.textContent = 'Select and copy manually';
		}
		setTimeout(() => {
			copyTokenBtn.textContent = 'Copy';
		}, 2000);
	});

	pageLoaders['#developer'] = () => {
		loadTokens();
		document.getElementById('api-host').textContent = window.location.origin;
	};

	// Initial navigation - load the page from URL hash (after all loaders registered)
	let initialHash = window.location.hash || defaultHash;
	if (!document.querySelector(initialHash)) {
		initialHash = defaultHash;
		window.history.replaceState(null, null, defaultHash);
	}
	navigateToPage(initialHash);

	const appearanceSelect = document.getElementById('appearance-theme');
	if (appearanceSelect) {
		appearanceSelect.value = window.miraGetTheme();
		appearanceSelect.addEventListener('change', () => {
			window.miraSetTheme(appearanceSelect.value);
		});
	}

	const btnEditMemories = document.getElementById('btn-edit-memories');
	if (btnEditMemories) btnEditMemories.addEventListener('click', () => {
		window.location.href = '/memories';
	});
});
