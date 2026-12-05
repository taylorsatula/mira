/**
 * VERIFY-MAGIC-LINK-PAGE.JS - completes a multi-mode email sign-in.
 *
 * The emailed link (auth/service.py:_send_magic_link_email) opens this page
 * with ?token=. The token is spent only by the button press, never at load,
 * because mail scanners open links and would use up the single-use token.
 *
 * This page runs before any session exists, so it posts to /v1/auth/verify
 * with fetch directly: MiraAPIClient's constructor opens the chat socket and
 * its CSRF mint needs a session.
 */
(function () {
    'use strict';

    const token = new URLSearchParams(window.location.search).get('token') || '';
    // Keep the token out of history and out of any later copy of the address bar.
    window.history.replaceState(null, '', window.location.pathname);

    const status = document.getElementById('verify-status');
    const button = document.getElementById('verify-btn');

    if (!token) {
        status.textContent = 'This sign-in link is incomplete. Request a new one.';
        button.disabled = true;
        return;
    }

    button.addEventListener('click', async () => {
        button.disabled = true;
        status.textContent = 'Signing in…';
        let body = null;
        try {
            const response = await fetch('/v1/auth/verify', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ token }),
                credentials: 'include'
            });
            body = await response.json().catch(() => null);
            if (response.ok && body && body.success === true) {
                window.location.replace('/chat');
                return;
            }
        } catch (error) {
            status.textContent = `Could not reach MIRA: ${error.message}. Try again.`;
            button.disabled = false;
            return;
        }
        const message = body && body.error && body.error.message;
        const reason = message ? message.replace(/[.!?]?$/, '.') : 'This sign-in link did not work.';
        status.textContent = `${reason} Request a new link.`;
    });
})();
