// Deep Research Agent - Frontend JavaScript

// Configuration
const API_BASE = '/api';

// State Management
const state = {
    currentResults: null,
    isLoading: false,
    documents: [],
    history: [],

    // New UI state
    view: 'landing', // 'landing' | 'workspace'
    chat: []
};

// DOM Elements
const elements = {
    // Views
    landingView: document.getElementById('landingView'),
    workspaceView: document.getElementById('workspaceView'),

    // Search (landing)
    searchInput: document.getElementById('searchInput'),
    searchBtn: document.getElementById('searchBtn'),
    includeLocal: document.getElementById('includeLocal'),
    includeWeb: document.getElementById('includeWeb'),
    maxResults: document.getElementById('maxResults'),

    // Workspace (report)
    reportTitle: document.getElementById('reportTitle'),
    reportMeta: document.getElementById('reportMeta'),
    reportStatus: document.getElementById('reportStatus'),
    reportContainer: document.getElementById('reportContainer'),
    copyReportBtn: document.getElementById('copyReportBtn'),
    downloadPdfBtn: document.getElementById('downloadPdfBtn'),
    newSearchBtn: document.getElementById('newSearchBtn'),

    // Sidebar filters
    includeLocalSidebar: document.getElementById('includeLocalSidebar'),
    includeWebSidebar: document.getElementById('includeWebSidebar'),
    filterChips: document.getElementById('filterChips'),

    // Chat (UI only)
    chatMessages: document.getElementById('chatMessages'),
    chatForm: document.getElementById('chatForm'),
    chatInput: document.getElementById('chatInput'),

    // Toast
    toastContainer: document.getElementById('toastContainer')
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
});

function initializeApp() {
    initializeTheme();
    setupEventListeners();
    setupAutoGrowSearchInput();
    setupInlineFollowUp();
    setupImportFiles();

    // Old UI sections (Documents/History) are no longer rendered in the Jinja template.
    // Keeping the API calls disabled prevents errors.
    // loadInitialData();

    syncSidebarFiltersFromLanding();
    updateFilterChips();
}

function setupInlineFollowUp() {
    const form = document.getElementById('followUpForm');
    const input = document.getElementById('followUpInput');

    if (!form || !input) return;

    // Auto-grow follow-up textarea
    function autoGrow() {
        input.style.height = 'auto';
        input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
    }
    input.addEventListener('input', autoGrow);
    autoGrow();

    // Enter submits, Shift+Enter newline
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            form.requestSubmit();
        }
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const followUp = (input.value || '').trim();
        if (!followUp) {
            showToast('Please enter a follow-up question', 'warning');
            input.focus();
            return;
        }

        if (state.isLoading) return;

        // Ground follow-up in the current report.
        // IMPORTANT: Web search providers often enforce a short max query length
        // (e.g. 400 chars). Sending the entire report as part of `query` can
        // exceed that limit and break follow-ups.
        const composedQuery = followUp;

        try {
            const max = parseInt(elements.maxResults?.value || '5');
            const includeLocal = Boolean(elements.includeLocal?.checked);
            const includeWeb = Boolean(elements.includeWeb?.checked);

            // Stay on landing view and keep the main search input unchanged.
            // Follow-ups should not overwrite the primary search box.
            switchView('landing');
            setReportStatus(`Follow-up: ${followUp}`);
            renderInlineResultsLoading();
            setLoading(true);

            const results = await apiRequest('/research', {
                method: 'POST',
                body: JSON.stringify({
                    query: composedQuery,
                    max_web_results: max,
                    max_file_results: max,
                    include_local: includeLocal,
                    include_web: includeWeb
                })
            });

            state.currentResults = results;
            hydrateInlineResultsFromResults(results);

            // Keep the follow-up question in the follow-up box (requested).
            // Users often want to iterate/refine without retyping.
            // input.value = '';
            autoGrow();

            showToast('Follow-up completed', 'success');
        } catch (error) {
            setReportStatus(`Error: ${error.message}`);
            showToast(error.message, 'error');
        } finally {
            setLoading(false);
            clearReportStatusAfterDelay();
        }
    });
}

function renderInlineResultsLoading() {
    const root = document.getElementById('inlineResults');
    if (!root) return;

    const contentEl = root.querySelector('[data-inline-results-content]');
    if (!contentEl) return;

    root.classList.remove('hidden');

    contentEl.innerHTML = `
        <div class="report-loading">
            <div class="report-loading-line"></div>
            <div class="report-loading-line"></div>
            <div class="report-loading-line"></div>
            <div class="report-loading-line short"></div>
        </div>
    `;
}

function setupAutoGrowSearchInput() {
    const el = elements.searchInput;
    if (!el) return;

    // Only applies to the new textarea-based search input.
    const isTextarea = (el.tagName || '').toLowerCase() === 'textarea';
    if (!isTextarea) return;

    function autoGrow() {
        // Reset then grow to fit content.
        el.style.height = 'auto';
        el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
    }

    el.addEventListener('input', autoGrow);

    // Enter submits, Shift+Enter adds a newline.
    el.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            performSearch();
        }
    });

    // Initialize height for prefilled/remembered content.
    autoGrow();
}

function initializeTheme() {
    const storageKey = 'deep_research_theme';

    function applyTheme(theme) {
        const html = document.documentElement;
        if (theme === 'light') {
            html.setAttribute('data-theme', 'light');
        } else {
            html.removeAttribute('data-theme');
        }

        const toggle = document.getElementById('themeToggle');
        if (toggle) {
            const isLight = theme === 'light';
            toggle.setAttribute('aria-pressed', String(isLight));
            toggle.textContent = isLight ? 'Dark mode' : 'Light mode';
        }
    }

    // Load saved preference, else fall back to OS preference.
    let theme = null;
    try {
        theme = localStorage.getItem(storageKey);
    } catch (e) {
        // ignore
    }

    if (!theme) {
        const prefersLight = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
        theme = prefersLight ? 'light' : 'dark';
    }

    applyTheme(theme);
}

// Event Listeners
function setupEventListeners() {
    // Theme toggle (navbar)
    const themeToggle = document.getElementById('themeToggle');
    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            const storageKey = 'deep_research_theme';
            const html = document.documentElement;
            const isLight = html.getAttribute('data-theme') === 'light';
            const next = isLight ? 'dark' : 'light';

            if (next === 'light') {
                html.setAttribute('data-theme', 'light');
            } else {
                html.removeAttribute('data-theme');
            }

            themeToggle.setAttribute('aria-pressed', String(next === 'light'));
            themeToggle.textContent = next === 'light' ? 'Dark mode' : 'Light mode';

            try {
                localStorage.setItem(storageKey, next);
            } catch (e) {
                // ignore
            }
        });
    }

    // Search (landing)
    if (elements.searchBtn) {
        elements.searchBtn.addEventListener('click', performSearch);
    }
    if (elements.searchInput) {
        // For textarea search input, Enter handling is managed by setupAutoGrowSearchInput()
        // so Shift+Enter can create newlines.
        const isTextarea = (elements.searchInput.tagName || '').toLowerCase() === 'textarea';

        if (!isTextarea) {
            elements.searchInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') performSearch();
            });
        }

        elements.searchInput.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                elements.searchInput.value = '';
                elements.searchInput.blur();
            }
        });
    }

    // Keep sidebar toggles in sync with landing toggles
    if (elements.includeLocal) {
        elements.includeLocal.addEventListener('change', () => {
            syncSidebarFiltersFromLanding();
            updateFilterChips();
        });
    }
    if (elements.includeWeb) {
        elements.includeWeb.addEventListener('change', () => {
            syncSidebarFiltersFromLanding();
            updateFilterChips();
        });
    }

    if (elements.includeLocalSidebar) {
        elements.includeLocalSidebar.addEventListener('change', () => {
            syncLandingFiltersFromSidebar();
            updateFilterChips();
        });
    }
    if (elements.includeWebSidebar) {
        elements.includeWebSidebar.addEventListener('change', () => {
            syncLandingFiltersFromSidebar();
            updateFilterChips();
        });
    }

    // Workspace actions
    if (elements.newSearchBtn) {
        elements.newSearchBtn.addEventListener('click', () => {
            switchView('landing');
            if (elements.searchInput) {
                elements.searchInput.focus();
            }
        });
    }

    if (elements.copyReportBtn) {
        elements.copyReportBtn.addEventListener('click', copyReportToClipboard);
    }
    if (elements.downloadPdfBtn) {
        elements.downloadPdfBtn.addEventListener('click', downloadReportPdf);
    }

    // Chat (UI only)
    if (elements.chatForm) {
        elements.chatForm.addEventListener('submit', handleChatSubmit);
    }

    // Keyboard Navigation
    document.addEventListener('keydown', handleGlobalKeydown);
}

function setupImportFiles() {
    const fileInput = document.getElementById('importFile');
    const importBtn = document.getElementById('importBtn');

    if (!fileInput || !importBtn) return;

    importBtn.addEventListener('click', async () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) {
            showToast('Choose a file to import', 'warning');
            return;
        }

        const fd = new FormData();
        fd.append('file', file);

        importBtn.disabled = true;
        try {
            const resp = await fetch(`${API_BASE}/documents`, {
                method: 'POST',
                body: fd
            });

            if (!resp.ok) {
                const error = await resp.json().catch(() => ({ error: 'Failed to import file' }));
                throw new Error(error.error || 'Failed to import file');
            }

            const data = await resp.json().catch(() => ({}));
            const name = data.filename || file.name;
            showToast(`Imported: ${name}`, 'success');

            // Clear chooser so user can re-import another file.
            fileInput.value = '';
        } catch (e) {
            showToast(e.message || 'Import failed', 'error');
        } finally {
            importBtn.disabled = false;
        }
    });
}

function handleGlobalKeydown(e) {
    // Close modals on Escape
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal-overlay.active').forEach(modal => {
            closeModal(modal);
        });
    }
}

function switchView(view) {
    state.view = view;

    if (view === 'workspace') {
        if (elements.landingView) elements.landingView.classList.add('hidden');
        if (elements.workspaceView) {
            elements.workspaceView.classList.add('active');
            elements.workspaceView.setAttribute('aria-hidden', 'false');
        }
    } else {
        if (elements.landingView) elements.landingView.classList.remove('hidden');
        if (elements.workspaceView) {
            elements.workspaceView.classList.remove('active');
            elements.workspaceView.setAttribute('aria-hidden', 'true');
        }
    }
}

// API Functions
async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${API_BASE}${endpoint}`, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ error: 'Request failed' }));
            throw new Error(error.error || 'Request failed');
        }

        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

// Load Initial Data
async function loadInitialData() {
    await Promise.all([
        loadDocuments(),
        loadHistory()
    ]);
}

// Search Functions
async function performSearch() {
    const query = elements.searchInput?.value?.trim();

    if (!query) {
        showToast('Please enter a search query', 'warning');
        elements.searchInput?.focus();
        return;
    }

    if (state.isLoading) return;

    // Keep results under the search bar (stay on landing view).
    switchView('landing');

    // Smooth scroll so the user sees the results area right under the search.
    const searchSection = document.getElementById('searchSection');
    if (searchSection && typeof searchSection.scrollIntoView === 'function') {
        searchSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    setReportStatus(`Researching: ${query}`);
    renderReportLoading();

    setLoading(true);

    try {
        const max = parseInt(elements.maxResults?.value || '5');
        const includeLocal = Boolean(elements.includeLocal?.checked);
        const includeWeb = Boolean(elements.includeWeb?.checked);

        const results = await apiRequest('/research', {
            method: 'POST',
            body: JSON.stringify({
                query,
                max_web_results: max,
                max_file_results: max,
                include_local: includeLocal,
                include_web: includeWeb
            })
        });


        state.currentResults = results;
        hydrateInlineResultsFromResults(results);
        showToast('Research completed successfully', 'success');
    } catch (error) {
        setReportStatus(`Error: ${error.message}`);
        showToast(error.message, 'error');
    } finally {
        setLoading(false);
        clearReportStatusAfterDelay();
    }
}

function hydrateReportFromResults(results) {
    const query = results?.query || '—';
    const ts = results?.timestamp ? new Date(results.timestamp) : null;

    if (elements.reportTitle) {
        elements.reportTitle.textContent = query;
    }

    if (elements.reportMeta) {
        const parts = [];
        if (ts && !isNaN(ts.getTime())) parts.push(ts.toLocaleString());

        // If the user is viewing a web-only run, avoid showing redundant
        // “0 local / X web”. Keep the meta compact and non-repetitive.
        const webCount = results?.web_results?.length || 0;
        const localCount = results?.local_results?.length || 0;

        parts.push(`${webCount + localCount} sources`);

        if (localCount === 0 && webCount > 0) {
            parts.push(`${webCount} web`);
        } else if (webCount === 0 && localCount > 0) {
            parts.push(`${localCount} local`);
        } else {
            parts.push(`${localCount} local / ${webCount} web`);
        }

        elements.reportMeta.textContent = parts.join(' • ');
    }

    // Compose a richer markdown report from existing fields (no backend changes)
    const md = buildReportMarkdown(results);
    renderReportMarkdown(md);
}

function hydrateInlineResultsFromResults(results) {
    const query = results?.query || '';
    const summary = (results?.summary || '').trim();
    const web = results?.web_results || [];
    const local = results?.local_results || [];

    const root = document.getElementById('inlineResults');
    if (!root) {
        // Fallback: if inline container isn't present, render into workspace.
        hydrateReportFromResults(results);
        switchView('workspace');
        return;
    }

    const ts = results?.timestamp ? new Date(results.timestamp) : null;
    const metaParts = [];
    if (ts && !isNaN(ts.getTime())) metaParts.push(ts.toLocaleString());
    metaParts.push(`${web.length + local.length} sources`);

    // Same compactness rule for the inline results meta.
    if (local.length === 0 && web.length > 0) {
        metaParts.push(`${web.length} web`);
    } else if (web.length === 0 && local.length > 0) {
        metaParts.push(`${local.length} local`);
    } else {
        metaParts.push(`${local.length} local / ${web.length} web`);
    }

    const lines = [];
    if (summary) {
        lines.push(summary);
    } else {
        lines.push('No summary returned.');
    }

    // If the backend summary already contains a "Web sources" section (ranking
    // output does), don't duplicate it by appending the UI-generated list.
    const summaryHasWebSourcesSection = /^\s*web sources\s*$/im.test(summary);

    if (web.length && !summaryHasWebSourcesSection) {
        lines.push('');
        lines.push('## Web sources');
        for (const r of web) {
            const title = r.title || r.url || 'Source';
            const url = r.url || '';
            const source = r.source ? ` — ${r.source}` : '';

            // Use HTML anchor so we can force opening in a new tab.
            // marked will keep this anchor tag when rendering.
            const safeTitle = escapeHtml(title);
            const safeUrl = escapeHtml(url);
            lines.push(`- <a href="${safeUrl}" target="_blank" rel="noopener noreferrer">${safeTitle}</a>${source}`);
        }
    }

    if (local.length) {
        lines.push('');
        lines.push('## Local documents');
        for (const r of local) {
            const fn = r.filename || 'Document';
            const score = typeof r.relevance_score === 'number' ? ` (${Math.round(r.relevance_score * 100)}%)` : '';
            lines.push(`- ${fn}${score}`);
        }
    }

    root.classList.remove('hidden');

    const titleEl = root.querySelector('[data-inline-results-title]');
    const metaEl = root.querySelector('[data-inline-results-meta]');
    const contentEl = root.querySelector('[data-inline-results-content]');

    if (titleEl) titleEl.textContent = query || 'Research Results';
    if (metaEl) metaEl.textContent = metaParts.join(' • ');

    const markdown = lines.join('\n');
    const markedGlobal = window.marked;
    if (contentEl) {
        if (markedGlobal && typeof markedGlobal.parse === 'function') {
            contentEl.innerHTML = markedGlobal.parse(markdown);
        } else {
            contentEl.innerHTML = `<pre>${escapeHtml(markdown)}</pre>`;
        }
    }

    // Bring results into view under the search bar.
    root.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function buildReportMarkdown(results) {
    const query = results?.query || '';
    const summary = (results?.summary || '').trim();
    const web = results?.web_results || [];
    const local = results?.local_results || [];

    const lines = [];

    if (query) {
        lines.push(`# ${query}`);
        lines.push('');
    }

    if (summary) {
        // Your backend summary is already structured; treat it as markdown-ish.
        lines.push(summary);
        lines.push('');
    }

    if (web.length) {
        lines.push('## Web sources');
        for (const r of web) {
            const title = r.title || r.url || 'Source';
            const url = r.url || '';
            const source = r.source ? ` — ${r.source}` : '';

            const safeTitle = escapeHtml(title);
            const safeUrl = escapeHtml(url);
            lines.push(`- <a href="${safeUrl}" target="_blank" rel="noopener noreferrer">${safeTitle}</a>${source}`);
        }
        lines.push('');
    }

    if (local.length) {
        lines.push('## Local documents');
        for (const r of local) {
            const fn = r.filename || 'Document';
            const score = typeof r.relevance_score === 'number' ? ` (${Math.round(r.relevance_score * 100)}%)` : '';
            lines.push(`- ${fn}${score}`);
        }
        lines.push('');
    }

    if (!summary && !web.length && !local.length) {
        lines.push('No results found.');
    }

    return lines.join('\n');
}

function formatSummary(summary) {
    if (!summary || typeof summary !== 'string') return '';

    const lines = summary.split('\n');
    const sections = [];
    let currentSection = { title: null, bullets: [], body: [] };

    function pushSection() {
        if (!currentSection.title && currentSection.body.length === 0 && currentSection.bullets.length === 0) {
            return;
        }
        sections.push(currentSection);
        currentSection = { title: null, bullets: [], body: [] };
    }

    for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
            // Blank line: end of a logical block
            pushSection();
            continue;
        }

        const lower = line.toLowerCase();

        // Treat markdown-style headings or explicit section labels as titles
        if (
            line.startsWith('# ') ||
            line.startsWith('## ') ||
            line.startsWith('### ') ||
            lower.startsWith('key insights') ||
            lower.startsWith('summary') ||
            lower.startsWith('overview') ||
            lower.startsWith('recommendations') ||
            lower.startsWith('next steps')
        ) {
            pushSection();
            const title = line.replace(/^#+\s*/, '');
            currentSection.title = title;
            continue;
        }

        // Top-level bullets
        if (line.startsWith('•') || line.startsWith('- ')) {
            currentSection.bullets.push(line.replace(/^[-•]\s*/, ''));
            continue;
        }

        // Indented bullets (sub-points)
        if (rawLine.startsWith('  -') || rawLine.startsWith('    -')) {
            currentSection.bullets.push(line.replace(/^[-•]\s*/, ''));
            continue;
        }

        // Fallback: treat as body text
        currentSection.body.push(line);
    }

    pushSection();

    // Render structured HTML
    return sections.map(section => {
        let html = '<div class="summary-section">';

        if (section.title) {
            html += `<h4 class="summary-section-title">${escapeHtml(section.title)}</h4>`;
        }

        if (section.body.length > 0) {
            html += `<p class="summary-section-body">${escapeHtml(section.body.join(' '))}</p>`;
        }

        if (section.bullets.length > 0) {
            html += '<ul class="summary-list">';
            html += section.bullets
                .map(item => `<li class="summary-list-item">${escapeHtml(item)}</li>`)
                .join('');
            html += '</ul>';
        }

        html += '</div>';
        return html;
    }).join('');
}

function displayWebResults(results) {
    // Legacy UI no longer used in the Jinja split-pane view.
    return;
}

function displayLocalResults(results) {
    // Legacy UI no longer used in the Jinja split-pane view.
    return;
}

function setLoading(loading) {
    state.isLoading = loading;
    if (elements.searchBtn) {
        elements.searchBtn.disabled = loading;
        if (loading) {
            elements.searchBtn.classList.add('loading');
        } else {
            elements.searchBtn.classList.remove('loading');
        }
    }
}

// Documents Functions
// (Legacy UI removed from the new split-pane view; keep functions for later reuse.)
async function loadDocuments() {
    try {
        const data = await apiRequest('/documents');
        state.documents = data.documents || [];
        // displayDocuments(state.documents);
    } catch (error) {
        console.error('Failed to load documents:', error);
    }
}

function displayDocuments(documents) {
    elements.documentCount.textContent = `${documents.length} documents`;
    
    if (documents.length === 0) {
        elements.documentsList.innerHTML = `
            <div class="no-results">
                <p>No documents found</p>
                <p style="font-size: 0.9rem; margin-top: 8px;">Add some documents to get started with local research</p>
            </div>
        `;
        return;
    }
    
    elements.documentsList.innerHTML = documents.map(doc => `
        <div class="document-card" data-filename="${escapeHtml(doc.filename)}">
            <h4>📄 ${escapeHtml(doc.filename)}</h4>
            <div class="document-meta">
                <span>${escapeHtml(doc.extension)}</span>
                <span>${doc.word_count} words</span>
                <span>${formatBytes(doc.size)}</span>
            </div>
        </div>
    `).join('');
    
    // Add click handlers
    elements.documentsList.querySelectorAll('.document-card').forEach(card => {
        card.addEventListener('click', () => {
            viewDocument(card.dataset.filename);
        });
    });
}

async function viewDocument(filename) {
    try {
        const doc = await apiRequest(`/documents/${encodeURIComponent(filename)}`);
        showDocumentDetail(doc);
    } catch (error) {
        showToast(error.message, 'error');
    }
}

function showDocumentDetail(doc) {
    elements.docDetailTitle.textContent = doc.filename;
    
    let html = `
        <div class="document-detail">
            <div style="margin-bottom: 20px; display: flex; gap: 16px; flex-wrap: wrap;">
                <span><strong>Extension:</strong> ${escapeHtml(doc.extension)}</span>
                <span><strong>Size:</strong> ${formatBytes(doc.size)}</span>
                <span><strong>Words:</strong> ${doc.word_count}</span>
            </div>
            <h4 style="margin-bottom: 12px;">Content:</h4>
            <pre>${escapeHtml(doc.content)}</pre>
    `;
    
    if (doc.excerpts && doc.excerpts.length > 0) {
        html += `
            <div class="excerpts">
                <h4>Relevant Excerpts:</h4>
                ${doc.excerpts.map(excerpt => `
                    <div class="excerpt">${escapeHtml(excerpt)}</div>
                `).join('')}
            </div>
        `;
    }
    
    html += '</div>';
    elements.docDetailContent.innerHTML = html;
    openModal(elements.docDetailModal);
}

async function handleAddDocument(e) {
    e.preventDefault();
    
    const fileInput = elements.docFile;
    const file = fileInput.files && fileInput.files[0];
    
    if (!file) {
        showToast('Please choose a file to upload', 'warning');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);
    
    try {
        const response = await fetch(`${API_BASE}/documents`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ error: 'Failed to add document' }));
            throw new Error(error.error || 'Failed to add document');
        }

        closeModal(elements.addDocModal);
        elements.addDocForm.reset();
        await loadDocuments();
        showToast('Document added successfully', 'success');
    } catch (error) {
        showToast(error.message, 'error');
    }
}

async function refreshDocuments() {
    try {
        await apiRequest('/documents/refresh', { method: 'POST' });
        await loadDocuments();
        showToast('Documents refreshed', 'success');
    } catch (error) {
        showToast(error.message, 'error');
    }
}

// History Functions
async function loadHistory() {
    try {
        const data = await apiRequest('/history?limit=10');
        state.history = data.history || [];
        displayHistory(state.history);
    } catch (error) {
        console.error('Failed to load history:', error);
    }
}

function displayHistory(history) {
    if (history.length === 0) {
        elements.historyList.innerHTML = `
            <div class="no-results">
                <p>No research history yet</p>
                <p style="font-size: 0.9rem; margin-top: 8px;">Your search history will appear here</p>
            </div>
        `;
        return;
    }
    
    elements.historyList.innerHTML = history.map(entry => `
        <div class="history-item">
            <span class="history-query">${escapeHtml(entry.query)}</span>
            <span class="history-meta">${formatDate(entry.timestamp)} • ${entry.result_count} results</span>
        </div>
    `).join('');
}

async function clearHistory() {
    if (!confirm('Are you sure you want to clear the research history?')) {
        return;
    }
    
    // Note: Backend doesn't have a clear history endpoint yet
    // For now, just reload the history
    await loadHistory();
    showToast('History refreshed', 'info');
}

// Export Functions
function exportResults() {
    if (!state.currentResults) {
        showToast('No results to export', 'warning');
        return;
    }
    
    try {
        const dataStr = JSON.stringify(state.currentResults, null, 2);
        const dataBlob = new Blob([dataStr], { type: 'application/json' });
        const url = URL.createObjectURL(dataBlob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `research_results_${Date.now()}.json`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
        
        showToast('Results exported successfully', 'success');
    } catch (error) {
        showToast('Failed to export results', 'error');
    }
}

function clearResults() {
    // Legacy UI no longer used.
    state.currentResults = null;
    if (elements.searchInput) elements.searchInput.value = '';
    renderReportMarkdown('');
    showToast('Results cleared', 'info');
}

// Modal Functions
function openModal(modal) {
    modal.classList.add('active');
    
    // Focus first input if available
    const firstInput = modal.querySelector('input, textarea');
    if (firstInput) {
        setTimeout(() => firstInput.focus(), 100);
    }
    
    // Prevent body scroll
    document.body.style.overflow = 'hidden';
}

function closeModal(modal) {
    modal.classList.remove('active');
    document.body.style.overflow = '';
}

// Toast Notifications
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span class="toast-message">${escapeHtml(message)}</span>
    `;
    
    elements.toastContainer.appendChild(toast);
    
    // Auto remove after 4 seconds
    setTimeout(() => {
        toast.style.animation = 'slideIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// Utility Functions
function escapeHtml(text) {
    if (typeof text !== 'string') return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

function formatDate(dateString) {
    const date = new Date(dateString);
    const now = new Date();
    const diff = now - date;
    
    // Less than a minute
    if (diff < 60000) {
        return 'Just now';
    }
    
    // Less than an hour
    if (diff < 3600000) {
        const minutes = Math.floor(diff / 60000);
        return `${minutes}m ago`;
    }
    
    // Less than a day
    if (diff < 86400000) {
        const hours = Math.floor(diff / 3600000);
        return `${hours}h ago`;
    }
    
    // Less than a week
    if (diff < 604800000) {
        const days = Math.floor(diff / 86400000);
        return `${days}d ago`;
    }
    
    // Otherwise show full date
    return date.toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
        year: 'numeric'
    });
}

// Add custom animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideInReverse {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);

// --- New UI helpers (split pane) ---
function syncSidebarFiltersFromLanding() {
    if (elements.includeLocalSidebar && elements.includeLocal) {
        elements.includeLocalSidebar.checked = Boolean(elements.includeLocal.checked);
    }
    if (elements.includeWebSidebar && elements.includeWeb) {
        elements.includeWebSidebar.checked = Boolean(elements.includeWeb.checked);
    }
}

function syncLandingFiltersFromSidebar() {
    if (elements.includeLocalSidebar && elements.includeLocal) {
        elements.includeLocal.checked = Boolean(elements.includeLocalSidebar.checked);
    }
    if (elements.includeWebSidebar && elements.includeWeb) {
        elements.includeWeb.checked = Boolean(elements.includeWebSidebar.checked);
    }
}

function updateFilterChips() {
    if (!elements.filterChips) return;

    const chips = [];
    const localOn = Boolean(elements.includeLocal?.checked);
    const webOn = Boolean(elements.includeWeb?.checked);

    chips.push({ label: localOn ? 'Local: ON' : 'Local: OFF', on: localOn });
    chips.push({ label: webOn ? 'Web: ON' : 'Web: OFF', on: webOn });

    elements.filterChips.innerHTML = chips
        .map(c => `<span class="filter-chip ${c.on ? 'on' : 'off'}">${escapeHtml(c.label)}</span>`)
        .join('');
}

function setReportStatus(text) {
    if (!elements.reportStatus) return;
    elements.reportStatus.textContent = text;
    elements.reportStatus.classList.remove('hidden');
}

function clearReportStatusAfterDelay() {
    if (!elements.reportStatus) return;
    setTimeout(() => {
        elements.reportStatus.classList.add('hidden');
    }, 1200);
}

function renderReportLoading() {
    if (!elements.reportContainer) return;
    elements.reportContainer.innerHTML = `
        <div class="report-loading">
            <div class="report-loading-line"></div>
            <div class="report-loading-line"></div>
            <div class="report-loading-line"></div>
            <div class="report-loading-line short"></div>
        </div>
    `;
}

function renderReportMarkdown(markdown) {
    const md = markdown || '';

    if (!elements.reportContainer) return;

    if (!md.trim()) {
        elements.reportContainer.innerHTML = `
            <div class="report-empty">
                <h3>Run a search to generate a report</h3>
                <p>Your report will appear here in a formatted, readable layout.</p>
            </div>
        `;
        return;
    }

    const markedGlobal = window.marked;
    if (markedGlobal && typeof markedGlobal.parse === 'function') {
        elements.reportContainer.innerHTML = markedGlobal.parse(md);
    } else {
        // Fallback: render as plain text
        elements.reportContainer.innerHTML = `<pre>${escapeHtml(md)}</pre>`;
    }
}

async function copyReportToClipboard() {
    const md = buildReportMarkdown(state.currentResults);
    if (!md.trim()) {
        showToast('Nothing to copy', 'warning');
        return;
    }

    try {
        await navigator.clipboard.writeText(md);
        showToast('Report copied', 'success');
    } catch (e) {
        showToast('Copy failed (browser permission)', 'error');
    }
}

function downloadReportPdf() {
    if (!elements.reportContainer) return;

    const html2pdfGlobal = window.html2pdf;
    if (!html2pdfGlobal) {
        showToast('PDF library failed to load', 'error');
        return;
    }

    const filename = `research_report_${Date.now()}.pdf`;

    html2pdfGlobal()
        .set({
            margin: 10,
            filename,
            image: { type: 'jpeg', quality: 0.95 },
            html2canvas: { scale: 2, useCORS: true },
            jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' }
        })
        .from(elements.reportContainer)
        .save();
}

function addChatMessage(role, text) {
    if (!elements.chatMessages) return;

    const msg = document.createElement('div');
    msg.className = `chat-bubble ${role}`;
    msg.textContent = text;
    elements.chatMessages.appendChild(msg);

    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

async function handleChatSubmit(e) {
    e.preventDefault();

    const text = elements.chatInput?.value?.trim();
    if (!text) return;

    // Treat sidebar chat as a follow-up query runner.
    // It will reuse the current filters and update the existing report in-place.

    addChatMessage('user', text);
    elements.chatInput.value = '';

    const hasReport = Boolean(
        state.currentResults &&
        (state.currentResults.summary || (state.currentResults.web_results || []).length || (state.currentResults.local_results || []).length)
    );

    // Keep follow-up queries short; don't embed full report context into `query`.
    // Otherwise downstream web search APIs may reject the request due to query
    // length limits.
    const composedQuery = text;

    try {
        const max = parseInt(elements.maxResults?.value || '5');
        const includeLocal = Boolean(elements.includeLocal?.checked);
        const includeWeb = Boolean(elements.includeWeb?.checked);

        // If the user is on landing view, update inline results there;
        // otherwise update the workspace report.
        const useInline = state.view === 'landing' && Boolean(document.getElementById('inlineResults'));

        if (useInline) {
            setReportStatus(`Follow-up: ${text}`);
            renderReportLoading();
        } else {
            switchView('workspace');
            setReportStatus(`Follow-up: ${text}`);
            renderReportLoading();
        }

        setLoading(true);

        const results = await apiRequest('/research', {
            method: 'POST',
            body: JSON.stringify({
                query: composedQuery,
                max_web_results: max,
                max_file_results: max,
                include_local: includeLocal,
                include_web: includeWeb
            })
        });

        state.currentResults = results;

        if (useInline) {
            hydrateInlineResultsFromResults(results);
        } else {
            hydrateReportFromResults(results);
        }

        showToast('Follow-up completed', 'success');
        addChatMessage('assistant', 'Updated the report with your follow-up.');
    } catch (error) {
        setReportStatus(`Error: ${error.message}`);
        showToast(error.message, 'error');
        addChatMessage('assistant', `Error running follow-up: ${error.message}`);
    } finally {
        setLoading(false);
        clearReportStatusAfterDelay();
    }
}

// Expose functions globally for inline event handlers
window.viewDocument = viewDocument;