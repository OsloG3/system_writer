// Tailwind shared config
// Palette: a lichess-style flat dark theme. Everything is warm neutral
// grey/brown; the ONLY color on the site belongs to suits, cards and the
// bidding/vulnerability markers themselves.
if (typeof tailwind !== 'undefined') {
    tailwind.config = {
        darkMode: "class",
        theme: {
            extend: {
                colors: {
                    "outline-variant": "#45423e",
                    "primary-container": "#3d3a36",
                    "on-tertiary-fixed-variant": "#bababa",
                    "surface-variant": "#302e2c",
                    "surface-dim": "#1d1b19",
                    "on-surface": "#bababa",
                    "inverse-on-surface": "#161512",
                    "on-background": "#bababa",
                    "primary-fixed-dim": "#4a4642",
                    "on-secondary-fixed": "#e8e6e3",
                    "tertiary-dim": "#6f6c68",
                    "on-error-container": "#e8e6e3",
                    "on-tertiary-fixed": "#e8e6e3",
                    primary: "#bababa",
                    "secondary-fixed": "#3d3a36",
                    background: "#161512",
                    "tertiary-container": "#4a4642",
                    "inverse-primary": "#302e2c",
                    "surface-container-highest": "#3d3a36",
                    "error-container": "#4a4642",
                    "on-error": "#161512",
                    "error-dim": "#8f8c88",
                    tertiary: "#8f8c88",
                    "on-tertiary-container": "#e8e6e3",
                    "on-secondary": "#161512",
                    "surface-bright": "#3d3a36",
                    surface: "#262421",
                    "primary-fixed": "#4a4642",
                    "secondary-fixed-dim": "#4a4642",
                    "surface-container": "#262421",
                    error: "#b5b1ad",
                    "secondary-container": "#3d3a36",
                    "surface-container-high": "#302e2c",
                    "inverse-surface": "#e8e6e3",
                    "on-primary-container": "#e8e6e3",
                    "on-secondary-fixed-variant": "#bababa",
                    "on-primary-fixed": "#e8e6e3",
                    "tertiary-fixed": "#4a4642",
                    "surface-tint": "#8f8c88",
                    "on-surface-variant": "#908f8d",
                    "primary-dim": "#8f8c88",
                    secondary: "#7a7672",
                    "on-secondary-container": "#bababa",
                    "surface-container-low": "#211f1d",
                    outline: "#5c5854",
                    "on-primary-fixed-variant": "#bababa",
                    "on-tertiary": "#161512",
                    "surface-container-lowest": "#1a1917",
                    "secondary-dim": "#5c5854",
                    "tertiary-fixed-dim": "#5c5854",
                    "on-primary": "#161512",
                    // game palette (all neutral; suits/cards keep their own colors)
                    felt: "#302e2c",
                    "felt-dark": "#262421",
                    "felt-deep": "#1d1b19",
                    gold: "#8f8c88",
                    "gold-light": "#e8e6e3",
                    "on-gold": "#161512",
                    ink: "#161512",
                    "ink-light": "#2b2a27",
                    "ink-lighter": "#3d3a36",
                },
                fontFamily: {
                    headline: ["Manrope"],
                    body: ["Work Sans"],
                    label: ["Inter"],
                },
                borderRadius: {
                    DEFAULT: "0.1875rem",
                    lg: "0.375rem",
                    xl: "0.75rem",
                    "2xl": "1rem",
                    full: "0.75rem",
                },
            },
        },
    };
}

// Suit-spade favicon for every page
(function () {
    const link = document.createElement("link");
    link.rel = "icon";
    link.href =
        "data:image/svg+xml," +
        encodeURIComponent(
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>" +
            "<rect width='24' height='24' rx='5' fill='#161512'/>" +
            "<path d='M12 3.5 5.2 10.4c-1.7 1.8-1.5 4.4.2 5.6 1.4.9 3 .6 4-.4l-1.1 4h7.4l-1.1-4c1 1 2.6 1.3 4 .4 1.7-1.2 1.9-3.8.2-5.6L12 3.5z' fill='#bababa'/>" +
            "</svg>",
        );
    document.head.appendChild(link);
})();

// Escape a string for safe insertion into innerHTML
function escapeHtml(text) {
    return String(text === null || text === undefined ? "" : text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

// Escape text and colorize bridge suit symbols
function colorSuits(text) {
    return escapeHtml(text)
        .replace(/♣/g, '<span style="color:green;">♣</span>')
        .replace(/♦/g, '<span style="color:red;">♦</span>')
        .replace(/♥/g, '<span style="color:red;">♥</span>')
        .replace(/♠/g, '<span style="color:green;">♠</span>');
}

// Sentinel section tab that renders every root node on a single page.
const ALL_SECTIONS = "__all";

// Tab bar picking which root node (section) of a system is on screen.
// Used by the view and edit pages: one root per page, switched at the top.
function rootTabsHtml(roots, selectedId) {
    if (!roots || roots.length === 0) return "";
    return `
        <div class="flex items-center gap-2 flex-wrap mb-6">
            <span class="text-[10px] uppercase tracking-widest text-outline font-label font-bold mr-1">Section</span>
            ${roots
                .map(
                    (r) => `
                <button data-root-tab="${escapeHtml(r.id)}" class="px-3.5 py-1.5 rounded-full font-label text-sm font-semibold transition-colors ${
                    r.id === selectedId
                        ? "bg-primary text-on-primary"
                        : "bg-surface-container text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface"
                }">${colorSuits(r.name || "Untitled")}</button>`,
                )
                .join("")}
        </div>`;
}

// Section tab bar with the "Full" (all sections) option first. Shared by the
// view and edit pages so the ordering and sentinel stay consistent.
function sectionTabsHtml(roots, selectedId) {
    return rootTabsHtml(
        [{ id: ALL_SECTIONS, name: "Full" }].concat(roots || []),
        selectedId,
    );
}

// Render the body of a text-only section: plain lines, with consecutive
// "- " / "• " lines grouped into a bullet list. Suit symbols are colorized
// exactly like everywhere else. Returns safe HTML.
function textBodyHtml(text) {
    const lines = String(text === null || text === undefined ? "" : text).split(
        "\n",
    );
    let html = "";
    let inList = false;
    for (const line of lines) {
        const bullet = line.match(/^\s*[-•]\s+(.*)$/);
        if (bullet) {
            if (!inList) {
                html += '<ul class="text-section-list">';
                inList = true;
            }
            html += "<li>" + colorSuits(bullet[1]) + "</li>";
        } else {
            if (inList) {
                html += "</ul>";
                inList = false;
            }
            html +=
                '<div class="text-section-line">' +
                (line.trim() === "" ? "&nbsp;" : colorSuits(line)) +
                "</div>";
        }
    }
    if (inList) html += "</ul>";
    return html;
}

// Small transient notification at the bottom of the screen
function showToast(message, isError) {
    const existing = document.getElementById("app-toast");
    if (existing) existing.remove();
    const toast = document.createElement("div");
    toast.id = "app-toast";
    toast.className = "app-toast" + (isError ? " app-toast-error" : "");
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.classList.add("show"), 10);
    setTimeout(() => {
        toast.classList.remove("show");
        setTimeout(() => toast.remove(), 300);
    }, 2200);
}

// Copy text (a share link) to the clipboard. Uses the async Clipboard API
// where available and falls back to a hidden textarea + execCommand for
// older browsers and non-secure contexts. Resolves to true on success.
async function copyToClipboard(text) {
    try {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            return true;
        }
    } catch (e) {
        /* fall through to the legacy path */
    }
    try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-1000px";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        ta.remove();
        return ok;
    } catch (e) {
        return false;
    }
}

// ---- Accounts and permissions ----

window.currentUser = null; // username of the logged-in user, or null
window.appUnlocked = false; // legacy alias for "logged in"
window.currentTree = null; // tree loaded by the current page (set by pages)
// Hand-display setting, one per account: "cards" draws your hand and the
// tabled dummy as big card faces, "diagram" as compact suit lines. Shared by
// bid only, play bridge and drills; the server is the source of truth.
window.cardView = "cards";

// Query the server for the current auth state, update UI and notify pages
async function refreshAuthState() {
    try {
        const res = await fetch("/api/auth");
        const data = await res.json();
        window.currentUser = data.loggedIn ? data.username : null;
        window.googleClientId = data.googleClientId || null;
        window.cardView = data.cardView === "diagram" ? "diagram" : "cards";
    } catch (e) {
        window.currentUser = null;
    }
    window.appUnlocked = !!window.currentUser;
    applyAuthUI();
    document.dispatchEvent(new CustomEvent("authchange"));
}

function cardViewIsDiagram() {
    return window.cardView === "diagram";
}

// Flip or set the hand-display setting: applied at once so the page can
// re-render without a reload, then persisted to the account. A failure to
// persist only shows a toast — the local choice stays for this page.
async function setCardView(mode) {
    const next = mode === "diagram" ? "diagram" : "cards";
    window.cardView = next;
    try {
        const res = await fetch("/api/user/card-view", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ cardView: next }),
        });
        if (!res.ok) showToast("Could not save the hand display setting", true);
    } catch (e) {
        showToast("Could not save the hand display setting", true);
    }
}

// Render the login button or the user chip + logout in the header
function applyAuthUI() {
    const authArea = document.getElementById("authArea");
    if (authArea) {
        authArea.innerHTML = window.currentUser
            ? `<div class="flex items-center gap-1.5 sm:gap-2">
                    <span class="hidden md:flex items-center gap-1.5 px-2.5 py-1 bg-white/10 border border-white/15 rounded-full text-xs font-label text-white/85">
                        <span class="flex items-center justify-center w-4 h-4 rounded-full bg-gradient-to-b from-gold-light to-gold text-on-gold text-[9px] font-headline font-extrabold">${escapeHtml(window.currentUser[0] || "?").toUpperCase()}</span>
                        ${escapeHtml(window.currentUser)}
                    </span>
                    <button onclick="logoutNow()" title="Log out" class="flex items-center gap-1 sm:gap-2 px-2 sm:px-3 py-1.5 bg-white/10 border border-white/15 text-white/80 rounded font-label text-sm hover:bg-white/20 hover:text-white transition-colors">
                        <span class="material-symbols-outlined text-sm">logout</span>
                        <span class="hidden sm:inline">Log out</span>
                    </button>
               </div>`
            : `<button onclick="showAuthDialog('login')" title="Log in" class="flex items-center gap-1 sm:gap-2 px-3 sm:px-4 py-1.5 bg-gradient-to-b from-gold-light to-gold text-on-gold rounded-full font-label text-sm font-semibold hover:brightness-105 shadow-[0_2px_0_rgba(0,0,0,0.35)] transition-all active:translate-y-px active:shadow-none">
                    <span class="material-symbols-outlined text-sm">login</span>
                    <span class="hidden sm:inline">Log in</span>
               </button>`;
    }
}

// Show/hide per-tree action buttons once the tree and user are known
function applyTreePerms(tree) {
    const canEdit = treeCanEdit(tree);
    const owner = treeIsOwner(tree);
    document.querySelectorAll("[data-edit-required]").forEach((el) => {
        el.style.display = canEdit ? "" : "none";
    });
    document.querySelectorAll("[data-owner-required]").forEach((el) => {
        el.style.display = owner ? "" : "none";
    });
}

// The owner and the editors they added may edit; legacy trees with no
// owner may be edited by any logged-in user
function treeCanEdit(tree) {
    if (!tree || !window.currentUser) return false;
    if (!tree.owner) return true;
    if (tree.owner === window.currentUser) return true;
    return (tree.editors || []).includes(window.currentUser);
}

function treeIsOwner(tree) {
    if (!tree || !window.currentUser) return false;
    return !tree.owner || tree.owner === window.currentUser;
}

// ---- Login / register dialog ----

function showAuthDialog(tab) {
    closeAuthDialog();
    const mode = tab === "register" ? "register" : "login";
    const overlay = document.createElement("div");
    overlay.id = "authOverlay";
    overlay.className = "unlock-overlay";
    overlay.innerHTML = `
        <div class="unlock-card">
            <span class="material-symbols-outlined text-primary text-3xl mb-2">person</span>
            <div class="flex gap-2 mb-3 w-full">
                <button type="button" id="tabLogin" class="flex-1 py-1.5 rounded font-label text-sm transition-colors">Log in</button>
                <button type="button" id="tabRegister" class="flex-1 py-1.5 rounded font-label text-sm transition-colors">Create account</button>
            </div>
            <p id="authSubtitle" class="text-sm text-on-surface-variant mb-4"></p>
            <form id="authForm">
                <input id="authUser" type="text" autocomplete="username" placeholder="Username" class="unlock-input mb-2" />
                <input id="authPass" type="password" autocomplete="current-password" placeholder="Password" class="unlock-input" />
                <input id="authPass2" type="password" autocomplete="new-password" placeholder="Confirm password" class="unlock-input mt-2" style="display:none;" />
                <div id="authError" class="text-xs mt-2" style="color:#b5b1ad; display:none;"></div>
                <div class="flex justify-end gap-2 mt-4">
                    <button type="button" id="authCancel" class="px-4 py-2 bg-surface-container text-on-surface-variant rounded font-label text-sm hover:bg-surface-container-high transition-colors">Cancel</button>
                    <button type="submit" id="authSubmit" class="px-4 py-2 bg-primary text-on-primary rounded font-label text-sm hover:bg-primary-dim transition-colors"></button>
                </div>
            </form>
            <div id="googleSignIn" class="mt-4" style="display:none;">
                <div class="flex items-center gap-2 mb-3 text-xs text-on-surface-variant">
                    <span class="flex-1 h-px bg-current opacity-20"></span>or<span class="flex-1 h-px bg-current opacity-20"></span>
                </div>
                <div id="googleBtn" class="flex justify-center"></div>
                <p class="text-[11px] text-on-surface-variant mt-3 text-center">By continuing with Google you agree to our <a href="/privacy" target="_blank" rel="noopener" class="underline">Privacy Policy</a>.</p>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);
    initGoogleButton(overlay);

    let currentMode = mode;
    const userInput = overlay.querySelector("#authUser");
    const passInput = overlay.querySelector("#authPass");
    const pass2Input = overlay.querySelector("#authPass2");
    const errorEl = overlay.querySelector("#authError");

    function paintMode() {
        const register = currentMode === "register";
        overlay.querySelector("#tabLogin").className =
            "flex-1 py-1.5 rounded font-label text-sm transition-colors " +
            (register
                ? "bg-surface-container text-on-surface-variant"
                : "bg-primary text-on-primary");
        overlay.querySelector("#tabRegister").className =
            "flex-1 py-1.5 rounded font-label text-sm transition-colors " +
            (register
                ? "bg-primary text-on-primary"
                : "bg-surface-container text-on-surface-variant");
        overlay.querySelector("#authSubtitle").textContent = register
            ? "Create an account to build your own systems and edit ones you are added to."
            : "Log in to create systems and edit the ones you own or were added to.";
        pass2Input.style.display = register ? "" : "none";
        passInput.autocomplete = register ? "new-password" : "current-password";
        overlay.querySelector("#authSubmit").textContent = register
            ? "Create account"
            : "Log in";
        errorEl.style.display = "none";
    }
    overlay.querySelector("#tabLogin").onclick = () => {
        currentMode = "login";
        paintMode();
    };
    overlay.querySelector("#tabRegister").onclick = () => {
        currentMode = "register";
        paintMode();
    };
    paintMode();

    userInput.focus();
    overlay.querySelector("#authCancel").onclick = closeAuthDialog;
    overlay.addEventListener("click", (e) => {
        if (e.target === overlay) closeAuthDialog();
    });
    overlay.querySelector("#authForm").onsubmit = async (e) => {
        e.preventDefault();
        const username = userInput.value.trim();
        const password = passInput.value;
        if (currentMode === "register" && password !== pass2Input.value) {
            errorEl.textContent = "Passwords do not match";
            errorEl.style.display = "block";
            return;
        }
        const submit = overlay.querySelector("#authSubmit");
        submit.disabled = true;
        const res = await fetch(
            currentMode === "register" ? "/api/register" : "/api/login",
            {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ username: username, password: password }),
            },
        );
        submit.disabled = false;
        if (res.ok) {
            const data = await res.json();
            closeAuthDialog();
            showToast(
                currentMode === "register"
                    ? "Account created, welcome " + data.username
                    : "Logged in as " + data.username,
            );
            refreshAuthState();
        } else {
            let msg = currentMode === "register" ? "Registration failed" : "Incorrect username or password";
            try {
                const data = await res.json();
                if (data.error) msg = data.error;
            } catch (e) {}
            errorEl.textContent = msg;
            errorEl.style.display = "block";
            passInput.value = "";
            pass2Input.value = "";
            passInput.focus();
        }
    };
}

// ---- Google sign-in ----

let googleScriptPromise = null;

// Load the Google Identity Services script once
function loadGoogleScript() {
    if (!googleScriptPromise) {
        googleScriptPromise = new Promise((resolve, reject) => {
            const s = document.createElement("script");
            s.src = "https://accounts.google.com/gsi/client";
            s.async = true;
            s.onload = resolve;
            s.onerror = () => {
                googleScriptPromise = null;
                reject(new Error("could not load google sign-in"));
            };
            document.head.appendChild(s);
        });
    }
    return googleScriptPromise;
}

// Render the "Sign in with Google" button inside the auth dialog when the
// server advertises a client ID
async function initGoogleButton(overlay) {
    if (!window.googleClientId) return;
    const wrap = overlay.querySelector("#googleSignIn");
    const btn = overlay.querySelector("#googleBtn");
    try {
        await loadGoogleScript();
    } catch (e) {
        return;
    }
    if (!document.body.contains(btn)) return; // dialog closed meanwhile
    google.accounts.id.initialize({
        client_id: window.googleClientId,
        callback: onGoogleCredential,
    });
    google.accounts.id.renderButton(btn, {
        theme: "outline",
        size: "large",
        shape: "rectangular",
        text: "continue_with",
        width: 300,
    });
    wrap.style.display = "";
}

// Exchange the Google credential for a session cookie on our server.
// First-time logins answer chooseUsername: the user picks their username
// and the same (still valid) credential is posted again with it.
async function onGoogleCredential(response) {
    try {
        const res = await fetch("/api/auth/google", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ credential: response.credential }),
        });
        if (res.ok) {
            const data = await res.json();
            if (data.chooseUsername) {
                closeAuthDialog();
                showGoogleUsernameDialog(response.credential, data.suggested);
                return;
            }
            closeAuthDialog();
            showToast("Logged in as " + data.username);
            refreshAuthState();
            return;
        }
        let msg = "Google sign-in failed";
        try {
            const data = await res.json();
            if (data.error) msg = data.error;
        } catch (e) {}
        showToast(msg, true);
    } catch (e) {
        showToast("Google sign-in failed", true);
    }
}

// Username picker shown after a first-time Google sign-in
function showGoogleUsernameDialog(credential, suggested) {
    closeGoogleUsernameDialog();
    const overlay = document.createElement("div");
    overlay.id = "googleUsernameOverlay";
    overlay.className = "unlock-overlay";
    overlay.innerHTML = `
        <div class="unlock-card">
            <span class="material-symbols-outlined text-primary text-3xl mb-2">badge</span>
            <p class="text-sm text-on-surface-variant mb-4">
                Choose the username you want to be known by on Bridge Trainer.
            </p>
            <form id="googleUsernameForm">
                <input id="googleUsername" type="text" autocomplete="username" placeholder="Username"
                    class="unlock-input" minlength="3" maxlength="32" required />
                <div id="googleUsernameError" class="text-xs mt-2" style="color:#b5b1ad; display:none;"></div>
                <div class="flex justify-end gap-2 mt-4">
                    <button type="button" id="googleUsernameCancel" class="px-4 py-2 bg-surface-container text-on-surface-variant rounded font-label text-sm hover:bg-surface-container-high transition-colors">Cancel</button>
                    <button type="submit" id="googleUsernameSubmit" class="px-4 py-2 bg-primary text-on-primary rounded font-label text-sm hover:bg-primary-dim transition-colors">Continue</button>
                </div>
            </form>
        </div>
    `;
    document.body.appendChild(overlay);

    const input = overlay.querySelector("#googleUsername");
    const errorEl = overlay.querySelector("#googleUsernameError");
    input.value = suggested || "";
    input.focus();
    input.select();

    overlay.querySelector("#googleUsernameCancel").onclick = closeGoogleUsernameDialog;
    overlay.addEventListener("click", (e) => {
        if (e.target === overlay) closeGoogleUsernameDialog();
    });
    overlay.querySelector("#googleUsernameForm").onsubmit = async (e) => {
        e.preventDefault();
        const submit = overlay.querySelector("#googleUsernameSubmit");
        submit.disabled = true;
        try {
            const res = await fetch("/api/auth/google", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    credential: credential,
                    username: input.value.trim(),
                }),
            });
            if (res.ok) {
                const data = await res.json();
                closeGoogleUsernameDialog();
                showToast("Welcome " + data.username);
                refreshAuthState();
                return;
            }
            let msg = "Could not create the account";
            try {
                const data = await res.json();
                if (data.error) msg = data.error;
            } catch (err) {}
            errorEl.textContent = msg;
            errorEl.style.display = "block";
        } catch (err) {
            errorEl.textContent = "Could not create the account";
            errorEl.style.display = "block";
        }
        submit.disabled = false;
        input.focus();
    };
}

function closeGoogleUsernameDialog() {
    const overlay = document.getElementById("googleUsernameOverlay");
    if (overlay) overlay.remove();
}

function closeAuthDialog() {
    const overlay = document.getElementById("authOverlay");
    if (overlay) overlay.remove();
}

// Backwards-compatible name used by older call sites
function showUnlockDialog() {
    showAuthDialog("login");
}

async function logoutNow() {
    await fetch("/api/logout", { method: "POST" });
    showToast("Logged out");
    refreshAuthState();
}

// ---- Copying a system ----

// Duplicate the tree loaded on the current page as a new system owned by
// the current user, then open it in the editor
async function copyCurrentTree() {
    const tree = window.currentTree;
    if (!tree) return;
    if (!window.currentUser) {
        showAuthDialog("login");
        return;
    }
    const res = await fetch(`/api/tree/${tree.id}/copy`, { method: "POST" });
    if (res.ok) {
        const data = await res.json();
        window.location.href = "/edit/" + data.id;
    } else if (res.status === 401) {
        showAuthDialog("login");
    } else {
        showToast("Could not copy system", true);
    }
}

// ---- Sharing (managing editors) ----

// Open the sharing dialog for the tree loaded on the current page
function shareCurrentTree() {
    if (window.currentTree) showShareDialog(window.currentTree);
}

async function showShareDialog(tree) {
    closeShareDialog();
    let allUsers = [];
    try {
        const res = await fetch("/api/users");
        if (res.ok) allUsers = (await res.json()).users || [];
    } catch (e) {}

    const overlay = document.createElement("div");
    overlay.id = "shareOverlay";
    overlay.className = "unlock-overlay";
    overlay.innerHTML = `
        <div class="unlock-card">
            <span class="material-symbols-outlined text-primary text-3xl mb-2">group</span>
            <h2 class="font-headline font-bold text-on-surface text-lg mb-1">Sharing</h2>
            <p class="text-sm text-on-surface-variant mb-3">Editors can change this system, but only the owner can delete it or manage editors.</p>
            <div class="text-xs text-on-surface-variant mb-3">
                Owner: <span class="font-semibold">${tree.owner ? escapeHtml(tree.owner) : "<em>unclaimed (legacy system)</em>"}</span>
            </div>
            <div id="editorList" class="w-full space-y-1.5 mb-3"></div>
            <form id="addEditorForm" class="w-full">
                <div class="flex gap-2">
                    <input id="editorUser" type="text" list="editorUserList" placeholder="Username to add" autocomplete="off" class="unlock-input" />
                    <datalist id="editorUserList"></datalist>
                    <button type="submit" class="shrink-0 px-3 py-2 bg-primary text-on-primary rounded font-label text-sm hover:bg-primary-dim transition-colors">Add</button>
                </div>
                <div id="shareError" class="text-xs mt-2" style="color:#b5b1ad; display:none;"></div>
            </form>
            <div class="flex justify-end mt-4 w-full">
                <button type="button" id="shareClose" class="px-4 py-2 bg-surface-container text-on-surface-variant rounded font-label text-sm hover:bg-surface-container-high transition-colors">Close</button>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);

    const listEl = overlay.querySelector("#editorList");
    const errorEl = overlay.querySelector("#shareError");
    const userInput = overlay.querySelector("#editorUser");
    const datalist = overlay.querySelector("#editorUserList");

    function renderEditors() {
        const editors = tree.editors || [];
        listEl.innerHTML = editors.length
            ? editors
                  .map(
                      (u) => `
                <div class="flex items-center justify-between px-3 py-2 bg-surface-container-low rounded">
                    <span class="flex items-center gap-2 text-sm text-on-surface">
                        <span class="material-symbols-outlined text-base text-primary">edit</span>
                        ${escapeHtml(u)}
                    </span>
                    <button type="button" data-remove="${escapeHtml(u)}" title="Remove editor" class="px-2 py-1 bg-error-container/40 text-on-error-container rounded text-xs font-label hover:bg-error-container transition-colors">Remove</button>
                </div>`,
                  )
                  .join("")
            : `<p class="text-sm text-on-surface-variant italic">No editors yet.</p>`;
        listEl.querySelectorAll("[data-remove]").forEach((btn) => {
            btn.onclick = () => changeEditor(btn.dataset.remove, "remove");
        });
        datalist.innerHTML = allUsers
            .filter((u) => u !== tree.owner && !editors.includes(u))
            .map((u) => `<option value="${escapeHtml(u)}"></option>`)
            .join("");
    }

    async function changeEditor(username, action) {
        errorEl.style.display = "none";
        const res = await fetch(`/api/tree/${tree.id}/editors`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username: username, action: action }),
        });
        if (res.ok) {
            const data = await res.json();
            tree.editors = data.editors || [];
            renderEditors();
            showToast(
                action === "add"
                    ? `${username} can now edit`
                    : `${username} removed`,
            );
            document.dispatchEvent(new CustomEvent("editorschange"));
        } else {
            let msg = "Could not update editors";
            try {
                const data = await res.json();
                if (data.error) msg = data.error;
            } catch (e) {}
            errorEl.textContent = msg;
            errorEl.style.display = "block";
        }
    }

    overlay.querySelector("#addEditorForm").onsubmit = (e) => {
        e.preventDefault();
        const username = userInput.value.trim().toLowerCase();
        if (!username) return;
        userInput.value = "";
        changeEditor(username, "add");
    };
    overlay.querySelector("#shareClose").onclick = closeShareDialog;
    overlay.addEventListener("click", (e) => {
        if (e.target === overlay) closeShareDialog();
    });

    renderEditors();
    userInput.focus();
}

function closeShareDialog() {
    const overlay = document.getElementById("shareOverlay");
    if (overlay) overlay.remove();
}

// Delete the system identified by the current URL and go back home
async function deleteCurrentTree() {
    const id = window.location.pathname.split("/").pop();
    if (!confirm("Delete this system? This cannot be undone.")) return;
    const res = await fetch("/api/tree/" + id, { method: "DELETE" });
    if (res.ok) {
        window.treeDeleted = true;
        window.location.href = "/";
    } else if (res.status === 401) {
        showToast("Log in first", true);
        showAuthDialog("login");
    } else if (res.status === 403) {
        showToast("Only the owner can delete this system", true);
    } else {
        showToast("Delete failed", true);
    }
}

// Render the common page layout
function renderLayout(options) {
    // options: { mode: 'view' | 'edit' | 'practice' | 'play' | 'index', title: '', titleId: '', subtitle: '', badge: '', badgeColor: '' }
    const mode = options.mode || 'index';
    const badgeColor = options.badgeColor || 'bg-gold/90 text-on-gold';
    const modeLabel = mode === 'edit' ? 'Edit Mode' : mode === 'view' ? 'View Mode' : mode === 'practice' ? 'Practice Mode' : mode === 'bridge' ? 'Play Bridge' : mode === 'play' ? 'Bid Only' : mode === 'drill' ? 'Card Problems' : mode === 'analyze' ? 'Hand Analysis' : 'Home';

    const btnGhost = "flex items-center gap-1 sm:gap-2 px-2 sm:px-4 py-1.5 bg-[#3d3a36] text-[#e8e6e3] border border-white/10 rounded font-label text-sm hover:bg-[#4a4642] transition-all no-underline active:translate-y-px";
    const btnPrimary = "flex items-center gap-1 sm:gap-2 px-2 sm:px-4 py-1.5 bg-gradient-to-b from-gold-light to-gold text-on-gold rounded font-label text-sm hover:brightness-105 shadow-[0_2px_0_rgba(0,0,0,0.3)] transition-all no-underline active:translate-y-px active:shadow-none";
    const btnDanger = "flex items-center gap-1 sm:gap-2 px-2 sm:px-3 py-1.5 bg-error-container/40 text-on-error-container rounded font-label text-sm hover:bg-error-container/70 transition-all active:translate-y-px";
    const deleteBtn = `
        <button onclick="deleteCurrentTree()" title="Delete system" data-owner-required style="display:none;" class="${btnDanger}">
            <span class="material-symbols-outlined text-sm">delete</span>
            <span class="hidden sm:inline">Delete</span>
        </button>
    `;
    const shareBtn = `
        <button onclick="shareCurrentTree()" title="Manage editors" data-owner-required style="display:none;" class="${btnGhost}">
            <span class="material-symbols-outlined text-sm">group</span>
            <span class="hidden sm:inline">Share</span>
        </button>
    `;
    const pdfBtn = `
        <button onclick="downloadSystemPdf()" title="Download the whole system as a PDF" class="${btnGhost}">
            <span class="material-symbols-outlined text-sm">picture_as_pdf</span>
            <span class="hidden sm:inline">PDF</span>
        </button>
    `;

    let headerActions = '';
    if (mode === 'edit') {
        headerActions = `
            <button onclick="saveTree()" data-edit-required style="display:none;" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">save</span>
                <span class="hidden sm:inline">Save</span>
            </button>
            ${pdfBtn}
            ${shareBtn}
            <a id="viewLink" href="#" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">visibility</span>
                <span class="hidden sm:inline">View</span>
            </a>
            <a id="practiceLink" href="#" class="${btnPrimary}">
                <span class="material-symbols-outlined text-sm">school</span>
                <span class="hidden sm:inline">Practice</span>
            </a>
            ${deleteBtn}
        `;
    } else if (mode === 'view') {
        headerActions = `
            <a id="practiceLink" href="#" class="${btnPrimary}">
                <span class="material-symbols-outlined text-sm">school</span>
                <span class="hidden sm:inline">Practice</span>
            </a>
            <button onclick="copyCurrentTree()" title="Create your own copy of this system" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">content_copy</span>
                <span class="hidden sm:inline">Copy</span>
            </button>
            ${pdfBtn}
            <a id="editLink" href="#" data-edit-required style="display:none;" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">edit</span>
                <span class="hidden sm:inline">Edit</span>
            </a>
            ${shareBtn}
            ${deleteBtn}
        `;
    } else if (mode === 'practice') {
        headerActions = `
            <a id="viewLink" href="#" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">visibility</span>
                <span class="hidden sm:inline">View</span>
            </a>
            <a id="editLink" href="#" data-edit-required style="display:none;" class="${btnGhost}">
                <span class="material-symbols-outlined text-sm">edit</span>
                <span class="hidden sm:inline">Edit</span>
            </a>
            ${shareBtn}
            ${deleteBtn}
        `;
    }

    // The badge/title/subtitle block is tucked away by default; the info
    // button in the top app bar reveals it.
    const hasIntro = !!(options.badge || options.title || options.subtitle);
    const infoBtn = hasIntro
        ? `
            <button id="pageInfoBtn" onclick="togglePageInfo()" aria-controls="pageIntro" aria-expanded="false" title="About this page" aria-label="About this page" class="flex items-center justify-center w-9 h-9 shrink-0 rounded-full text-white/70 hover:text-white hover:bg-white/10 transition-colors">
                <span class="material-symbols-outlined text-lg">info</span>
            </button>
        `
        : '';

    const sideBase = "flex items-center gap-3 h-11 px-4 mx-3 rounded-xl font-label text-xs uppercase tracking-widest transition-all no-underline";
    const sideActive = `${sideBase} bg-white/10 text-gold-light shadow-[inset_0_0_0_1px_rgba(232,230,227,0.3)]`;
    const sideIdle = `${sideBase} text-white/55 hover:text-white hover:bg-white/8`;
    const sideLink = "flex items-center cursor-pointer";

    const sideAction = (mode === 'play' || mode === 'bridge') ? `
        <button onclick="newBoard(); closeSidebar();" class="mt-5 w-full py-2.5 bg-gradient-to-b from-gold-light to-gold text-on-gold rounded-xl font-label text-xs font-bold tracking-widest uppercase flex items-center justify-center gap-2 shadow-[0_3px_0_rgba(0,0,0,0.45)] hover:brightness-105 transition-all active:translate-y-0.5 active:shadow-none">
            <span class="material-symbols-outlined text-sm">casino</span>
            New Board
        </button>
    ` : mode === 'edit' ? `
        <button onclick="addNewRoot(); closeSidebar();" data-edit-required style="display:none;" class="mt-5 w-full py-2.5 bg-gradient-to-b from-gold-light to-gold text-on-gold rounded-xl font-label text-xs font-bold tracking-widest uppercase flex items-center justify-center gap-2 shadow-[0_3px_0_rgba(0,0,0,0.45)] hover:brightness-105 transition-all active:translate-y-0.5 active:shadow-none">
            <span class="material-symbols-outlined text-sm">add</span>
            New Root Node
        </button>
        <button onclick="addNewTextRoot(); closeSidebar();" data-edit-required style="display:none;" class="mt-2 w-full py-2.5 bg-white/10 border border-white/15 text-gold-light rounded-xl font-label text-xs font-bold tracking-widest uppercase flex items-center justify-center gap-2 hover:bg-white/15 transition-all active:translate-y-0.5">
            <span class="material-symbols-outlined text-sm">article</span>
            New Text Section
        </button>
    ` : '';

    return `
        <!-- TopAppBar: game HUD -->
        <header class="fixed top-0 z-50 bg-gradient-to-b from-ink to-ink-light text-white flex justify-between items-center px-3 sm:px-6 h-16 w-full border-b-2 border-black/40 shadow-[0_2px_12px_rgba(0,0,0,0.35)]">
            <div class="flex items-center gap-2 sm:gap-6 min-w-0">
                <button id="menuBtn" onclick="toggleSidebar()" aria-label="Open menu" title="Menu" class="md:hidden flex items-center justify-center w-9 h-9 shrink-0 rounded-full text-white/70 hover:bg-white/10 transition-colors">
                    <span class="material-symbols-outlined">menu</span>
                </button>
                <a href="/" class="flex items-center gap-2.5 no-underline shrink-0 group">
                    <span class="flex items-center justify-center w-9 h-9 rounded-xl bg-gradient-to-b from-gold-light to-gold shadow-[0_2px_0_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.4)] group-hover:scale-105 transition-transform">
                        <span class="text-ink text-lg font-headline font-extrabold leading-none select-none">G</span>
                    </span>
                    <span class="font-headline font-extrabold text-lg sm:text-xl text-white tracking-tight">Garbridge</span>
                </a>
            </div>
            <div class="flex items-center gap-1.5 sm:gap-3 shrink-0">
                <div id="authArea" class="flex items-center"></div>
                <div class="hidden lg:flex items-center bg-white/10 px-3 py-1 rounded-full text-xs font-label text-white/70 border border-white/10">
                    <span class="w-2 h-2 rounded-full bg-gold mr-2 animate-pulse-dot"></span>
                    ${modeLabel}
                </div>
                ${infoBtn}
                ${headerActions ? `
                    <div class="hidden sm:block h-6 w-[1px] bg-white/15"></div>
                    <div class="flex items-center gap-1.5 sm:gap-2.5">
                        ${headerActions}
                    </div>
                ` : ''}
            </div>
        </header>
        <div class="app-shell flex pt-16">
            <!-- SideNavBar: game menu -->
            <div id="sidebarBackdrop" onclick="closeSidebar()"></div>
            <aside id="sidebar" class="w-64 bg-gradient-to-b from-ink to-ink-light text-white flex flex-col h-full py-6 gap-y-1 border-r-2 border-black/30">
                <div class="px-6 mb-2">
                    ${sideAction}
                </div>
                <nav class="flex-grow space-y-1 overflow-y-auto">
                    <a href="/" onclick="closeSidebar()" class="${sideLink} ${mode === 'play' || mode === 'bridge' || mode === 'drill' || mode === 'analyze' ? sideIdle : sideActive}">
                        <span class="material-symbols-outlined text-lg">account_tree</span>
                        Collections
                    </a>
                    <a href="/play?m=bid" onclick="closeSidebar()" class="${sideLink} ${mode === 'play' ? sideActive : sideIdle} relative">
                        <span class="material-symbols-outlined text-lg">gavel</span>
                        Bid only
                        <span id="bidTurnDot" title="A partner table awaits your bid" class="hidden absolute top-1.5 right-2.5 w-2 h-2 rounded-full bg-[#8fd694] shadow-[0_0_6px_rgba(143,214,148,0.9)] animate-pulse-dot"></span>
                    </a>
                    <a href="/play?m=play" onclick="closeSidebar()" class="${sideLink} ${mode === 'bridge' ? sideActive : sideIdle}">
                        <span class="material-symbols-outlined text-lg">casino</span>
                        Play bridge
                    </a>
                    <a href="/drills" onclick="closeSidebar()" class="${sideLink} ${mode === 'drill' ? sideActive : sideIdle}">
                        <span class="material-symbols-outlined text-lg">style</span>
                        Card problems
                    </a>
                    <a href="/analyze" onclick="closeSidebar()" class="${sideLink} ${mode === 'analyze' ? sideActive : sideIdle}">
                        <span class="material-symbols-outlined text-lg">query_stats</span>
                        Hand analysis
                    </a>
                </nav>
                <div class="px-6 pt-4 mt-4 border-t border-white/10 text-[10px] text-white/35 font-label tracking-[0.2em] uppercase">
                    Bid · Practice · Conquer
                    <a href="/privacy" onclick="closeSidebar()" class="block mt-2 text-white/45 hover:text-white/80 transition-colors no-underline normal-case tracking-normal text-[11px]">Privacy Policy</a>
                </div>
            </aside>
            <!-- Main Content Area -->
            <main class="flex-grow overflow-y-auto bg-background min-w-0">
                <div class="max-w-4xl mx-auto p-4 sm:p-6 md:p-12 page-enter">
                    ${hasIntro ? `
                    <header id="pageIntro" class="page-intro mb-8 md:mb-10 hidden">
                        ${options.badge ? `
                            <div class="flex items-center gap-3 mb-4">
                                <span class="inline-flex items-center px-3 py-1 ${badgeColor} text-[10px] font-extrabold rounded-full uppercase tracking-[0.15em] shadow-sm">${options.badge}</span>
                            </div>
                        ` : ''}
                        ${options.title ? `
                            <h1 id="${options.titleId || 'pageTitle'}" class="text-3xl sm:text-4xl md:text-5xl font-headline font-extrabold text-on-surface tracking-tight mb-4">${options.title}</h1>
                        ` : ''}
                        ${options.subtitle ? `
                            <p class="text-base md:text-lg text-on-surface-variant leading-relaxed max-w-2xl font-body">${options.subtitle}</p>
                        ` : ''}
                    </header>
                    ` : ''}
                    <div id="main-content"></div>
                </div>
            </main>
        </div>
    `;
}

// ---- Page info block ----

// The badge/title/subtitle at the top of each page stays out of the way;
// the info button in the top app bar reveals it again.
function togglePageInfo(force) {
    const intro = document.getElementById("pageIntro");
    if (!intro) return;
    const show =
        typeof force === "boolean"
            ? force
            : intro.classList.contains("hidden");
    intro.classList.toggle("hidden", !show);
    const btn = document.getElementById("pageInfoBtn");
    if (btn) {
        btn.setAttribute("aria-expanded", show ? "true" : "false");
        btn.title = show ? "Hide page info" : "About this page";
    }
}

// ---- Mobile sidebar drawer ----

// Show or hide the green "your turn" dot on the sidebar's Bid only entry
// (a partner table is mid-match and waiting on this user's bid).
function setBidTurnDot(on) {
    const dot = document.getElementById('bidTurnDot');
    if (dot) dot.classList.toggle('hidden', !on);
}

function toggleSidebar(force) {
    const sidebar = document.getElementById("sidebar");
    if (!sidebar) return;
    const open = typeof force === "boolean" ? force : !sidebar.classList.contains("open");
    sidebar.classList.toggle("open", open);
    const backdrop = document.getElementById("sidebarBackdrop");
    if (backdrop) backdrop.classList.toggle("show", open);
    const btn = document.getElementById("menuBtn");
    if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
}

function closeSidebar() {
    toggleSidebar(false);
}

document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
        closeSidebar();
        togglePageInfo(false);
    }
});

window.addEventListener("resize", () => {
    if (window.innerWidth >= 768) closeSidebar();
});

// On every page, light the Bid only menu entry when a partner table is
// mid-match and waiting on this user's bid (the play page keeps the dot
// fresh itself while it polls the lobby).
document.addEventListener("DOMContentLoaded", () => {
    fetch("/api/play/team/list")
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
            if (d && d.games)
                setBidTurnDot(d.games.some((g) => g.inProgress && g.yourTurn));
        })
        .catch(() => {});
});

// ---- Home-screen install (PWA) ----
// The push service worker is registered site-wide (it used to be play-page
// only). On mobile, when the app is not installed yet, suggest adding it to
// the home screen: the native prompt where the browser offers one
// (beforeinstallprompt), and a short Share -> Add to Home Screen explainer on
// iOS Safari, which has no such event. A dismissal is remembered for 30 days.

(function () {
    if ("serviceWorker" in navigator) {
        navigator.serviceWorker.register("/sw.js").catch(() => {});
    }

    const DISMISS_KEY = "atheneum_install_dismissed";
    const DISMISS_MS = 30 * 24 * 3600 * 1000;
    let deferredPrompt = null;

    function isStandalone() {
        return (
            (window.matchMedia &&
                window.matchMedia("(display-mode: standalone)").matches) ||
            window.navigator.standalone === true
        );
    }
    function isMobile() {
        return (
            (window.matchMedia &&
                window.matchMedia("(pointer: coarse)").matches) ||
            window.innerWidth < 820
        );
    }
    function isIOS() {
        return (
            /iphone|ipad|ipod/i.test(navigator.userAgent) ||
            (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
        );
    }
    function dismissed() {
        try {
            const t = Number(localStorage.getItem(DISMISS_KEY) || 0);
            return t > 0 && Date.now() - t < DISMISS_MS;
        } catch (e) {
            return false;
        }
    }
    function rememberDismissal() {
        try {
            localStorage.setItem(DISMISS_KEY, String(Date.now()));
        } catch (e) {}
    }
    function hideBanner() {
        const el = document.getElementById("installBanner");
        if (el) el.remove();
    }

    const btnPrimary =
        "flex-shrink:0;border:0;border-radius:10px;padding:8px 14px;font:700 12px Inter,sans-serif;background:#e8e6e3;color:#161512;cursor:pointer;";
    const btnGhost =
        "flex-shrink:0;border:0;border-radius:10px;padding:8px 10px;font:600 12px Inter,sans-serif;background:transparent;color:#908f8d;cursor:pointer;";

    function showBanner(mode) {
        if (document.getElementById("installBanner") || !document.body) return;
        const el = document.createElement("div");
        el.id = "installBanner";
        el.style.cssText =
            "position:fixed;left:12px;right:12px;bottom:calc(12px + env(safe-area-inset-bottom));z-index:190;" +
            "display:flex;align-items:center;gap:10px;padding:12px 14px;border-radius:14px;" +
            "background:#302e2c;border:1px solid rgba(255,255,255,0.12);box-shadow:0 12px 32px rgba(0,0,0,0.5);";
        const msg =
            mode === "ios"
                ? 'Tap <b style="color:#bababa">Share</b>, then <b style="color:#bababa">Add to Home Screen</b>.'
                : "Add it to your home screen for full-screen play and turn alerts.";
        el.innerHTML = `
            <img src="/static/icon-192.png" alt="" style="width:34px;height:34px;border-radius:8px;flex-shrink:0;" />
            <div style="flex:1;min-width:0;">
                <div style="font:800 13px/1.25 Manrope,sans-serif;color:#e8e6e3;">Install Bridge Trainer</div>
                <div style="font:400 12px/1.35 Inter,sans-serif;color:#908f8d;">${msg}</div>
            </div>
            ${
                mode === "ios"
                    ? `<button id="installOkBtn" style="${btnPrimary}">Got it</button>`
                    : `<button id="installNowBtn" style="${btnPrimary}">Install</button>
                       <button id="installLaterBtn" style="${btnGhost}">Not now</button>`
            }`;
        document.body.appendChild(el);
        const now = document.getElementById("installNowBtn");
        if (now)
            now.onclick = async () => {
                hideBanner();
                if (!deferredPrompt) return;
                try {
                    deferredPrompt.prompt();
                    await deferredPrompt.userChoice;
                } catch (e) {}
                deferredPrompt = null;
            };
        const later = document.getElementById("installLaterBtn");
        if (later)
            later.onclick = () => {
                rememberDismissal();
                hideBanner();
            };
        const ok = document.getElementById("installOkBtn");
        if (ok)
            ok.onclick = () => {
                rememberDismissal();
                hideBanner();
            };
    }

    function maybeShow() {
        if (isStandalone() || dismissed() || !isMobile()) return;
        if (deferredPrompt) showBanner("prompt");
        else if (isIOS()) showBanner("ios");
    }

    window.addEventListener("beforeinstallprompt", (e) => {
        e.preventDefault(); // we show our own banner instead of the infobar
        deferredPrompt = e;
        maybeShow();
    });
    window.addEventListener("appinstalled", () => {
        deferredPrompt = null;
        hideBanner();
        rememberDismissal(); // never nag again
    });
    if (document.readyState === "loading")
        document.addEventListener("DOMContentLoaded", () =>
            setTimeout(maybeShow, 1500),
        );
    else setTimeout(maybeShow, 1500);
})();
