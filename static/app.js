// Deep Research Agent - Frontend JavaScript

// Configuration
const API_BASE = '/api';

// State Management
const state = {
    currentResults: null,
    isLoading: false,
    documents: [],
    history: []
};

// DOM Elements
const elements = {
    // Navigation
    navLinks: document.querySelectorAll('.nav-link'),
    
    // Search
    searchInput: document.getElementById('searchInput'),
    searchBtn: document.getElementById('searchBtn'),
    includeLocal: document.getElementById('includeLocal'),
    includeWeb: document.getElementById('includeWeb'),
    maxResults: document.getElementById('maxResults'),
    quickBtns: document.querySelectorAll('.quick-btn'),
    
    // Results
    resultsSection: document.getElementById('resultsSection'),
    resultsCount: document.getElementById('resultsCount'),
    summaryBox: document.getElementById('summaryBox'),
    summaryContent: document.getElementById('summaryContent'),
    webResults: document.getElementById('webResults'),
    webResultsColumn: document.getElementById('webResultsColumn'),
    localResults: document.getElementById('localResults'),
    localResultsColumn: document.getElementById('localResultsColumn'),
    exportBtn: document.getElementById('exportBtn'),
    clearBtn: document.getElementById('clearBtn'),
    
    // Documents
    documentsSection: document.getElementById('documentsSection'),
    documentCount: document.getElementById('documentCount'),
    documentsList: document.getElementById('documentsList'),
    addDocBtn: document.getElementById('addDocBtn'),
    refreshBtn: document.getElementById('refreshBtn'),
    
    // History
    historySection: document.getElementById('historySection'),
    historyList: document.getElementById('historyList'),
    clearHistoryBtn: document.getElementById('clearHistoryBtn'),
    
    // Modals
    addDocModal: document.getElementById('addDocModal'),
    docDetailModal: document.getElementById('docDetailModal'),
    addDocForm: document.getElementById('addDocForm'),
    docFilename: document.getElementById('docFilename'),
    docContent: document.getElementById('docContent'),
    docDetailTitle: document.getElementById('docDetailTitle'),
    docDetailContent: document.getElementById('docDetailContent'),
    
    // Toast
    toastContainer: document.getElementById('toastContainer')
};

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
});

function initializeApp() {
    setupEventListeners();
    loadInitialData();
}

// Event Listeners
function setupEventListeners() {
    // Navigation
    elements.navLinks.forEach(link => {
        link.addEventListener('click', handleNavigation);
    });
    
    // Search
    elements.searchBtn.addEventListener('click', performSearch);
    elements.searchInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') performSearch();
    });
    elements.searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            elements.searchInput.value = '';
            elements.searchInput.blur();
        }
    });
    
    // Quick Actions
    elements.quickBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const query = btn.dataset.query;
            elements.searchInput.value = query;
            performSearch();
        });
    });
    
    // Results Actions
    elements.exportBtn.addEventListener('click', exportResults);
    elements.clearBtn.addEventListener('click', clearResults);
    
    // Documents
    elements.addDocBtn.addEventListener('click', () => openModal(elements.addDocModal));
    elements.refreshBtn.addEventListener('click', refreshDocuments);
    
    // History
    elements.clearHistoryBtn.addEventListener('click', clearHistory);
    
    // Modals
    document.querySelectorAll('.modal-close, .btn-secondary').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const modalId = e.target.dataset.modal;
            if (modalId) {
                closeModal(document.getElementById(modalId));
            }
        });
    });
    
    document.querySelectorAll('.modal-overlay').forEach(overlay => {
        overlay.addEventListener('click', (e) => {
            if (e.target === overlay) {
                closeModal(overlay);
            }
        });
    });
    
    // Add Document Form
    elements.addDocForm.addEventListener('submit', handleAddDocument);
    
    // Keyboard Navigation
    document.addEventListener('keydown', handleGlobalKeydown);
}

function handleGlobalKeydown(e) {
    // Close modals on Escape
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal-overlay.active').forEach(modal => {
            closeModal(modal);
        });
    }
}

function handleNavigation(e) {
    const section = e.target.dataset.section;
    
    // Update active state
    elements.navLinks.forEach(link => link.classList.remove('active'));
    e.target.classList.add('active');
    
    // Scroll to section
    const sectionElement = document.getElementById(`${section}Section`);
    if (sectionElement) {
        sectionElement.scrollIntoView({ behavior: 'smooth' });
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
    const query = elements.searchInput.value.trim();
    
    if (!query) {
        showToast('Please enter a search query', 'warning');
        elements.searchInput.focus();
        return;
    }
    
    if (state.isLoading) return;
    
    setLoading(true);
    
    try {
        const results = await apiRequest('/research', {
            method: 'POST',
            body: JSON.stringify({
                query,
                max_web_results: parseInt(elements.maxResults.value),
                max_file_results: parseInt(elements.maxResults.value),
                include_local: elements.includeLocal.checked,
                include_web: elements.includeWeb.checked
            })
        });
        
        state.currentResults = results;
        displayResults(results);
        await loadHistory();
        
        showToast('Research completed successfully', 'success');
    } catch (error) {
        showToast(error.message, 'error');
    } finally {
        setLoading(false);
    }
}

function displayResults(results) {
    elements.resultsSection.classList.add('active');
    
    // Update results count
    const totalResults = (results.web_results?.length || 0) + (results.local_results?.length || 0);
    elements.resultsCount.textContent = `${totalResults} results`;
    
    // Display summary
    displaySummary(results.summary);
    
    // Display web results
    displayWebResults(results.web_results || []);
    
    // Display local results
    displayLocalResults(results.local_results || []);
    
    // Scroll to results
    setTimeout(() => {
        elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
    }, 100);
}

function displaySummary(summary) {
    if (!summary) {
        elements.summaryBox.style.display = 'none';
        return;
    }
    
    elements.summaryBox.style.display = 'block';
    elements.summaryContent.innerHTML = formatSummary(summary);
}

function formatSummary(summary) {
    return summary.split('\n').map(line => {
        if (line.startsWith('•') || line.startsWith('-')) {
            return `<p><strong>${escapeHtml(line)}</strong></p>`;
        }
        if (line.toLowerCase().includes('key') || line.toLowerCase().includes('insight')) {
            return `<p><strong>${escapeHtml(line)}</strong></p>`;
        }
        if (line.trim().startsWith('  -') || line.trim().startsWith('    -')) {
            return `<p style="margin-left: 24px;">${escapeHtml(line)}</p>`;
        }
        if (line.trim()) {
            return `<p>${escapeHtml(line)}</p>`;
        }
        return '';
    }).join('');
}

function displayWebResults(results) {
    if (results.length === 0) {
        elements.webResultsColumn.style.display = 'none';
        return;
    }
    
    elements.webResultsColumn.style.display = 'block';
    elements.webResults.innerHTML = results.map(result => `
        <div class="result-card">
            <h4>${escapeHtml(result.title)}</h4>
            <div class="result-meta">
                <span>📰 ${escapeHtml(result.source)}</span>
                <span>📅 ${escapeHtml(result.date)}</span>
                ${result.author ? `<span>✍️ ${escapeHtml(result.author)}</span>` : ''}
                <span class="relevance-badge">${(result.relevance_score * 100).toFixed(0)}%</span>
            </div>
            <p class="result-summary">${escapeHtml(result.summary)}</p>
        </div>
    `).join('');
}

function displayLocalResults(results) {
    if (results.length === 0) {
        elements.localResultsColumn.style.display = 'none';
        return;
    }
    
    elements.localResultsColumn.style.display = 'block';
    elements.localResults.innerHTML = results.map(result => `
        <div class="result-card">
            <h4>📄 ${escapeHtml(result.filename)}</h4>
            <div class="result-meta">
                <span>📊 ${result.word_count} words</span>
                <span>📁 ${escapeHtml(result.extension)}</span>
                <span class="relevance-badge">${(result.relevance_score * 100).toFixed(0)}%</span>
            </div>
            <p class="result-preview">${escapeHtml(result.preview)}</p>
        </div>
    `).join('');
}

function setLoading(loading) {
    state.isLoading = loading;
    elements.searchBtn.disabled = loading;
    
    if (loading) {
        elements.searchBtn.classList.add('loading');
    } else {
        elements.searchBtn.classList.remove('loading');
    }
}

// Documents Functions
async function loadDocuments() {
    try {
        const data = await apiRequest('/documents');
        state.documents = data.documents || [];
        displayDocuments(state.documents);
    } catch (error) {
        console.error('Failed to load documents:', error);
        showToast('Failed to load documents', 'error');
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
    
    const filename = elements.docFilename.value.trim();
    const content = elements.docContent.value.trim();
    
    if (!filename || !content) {
        showToast('Please fill in all fields', 'warning');
        return;
    }
    
    try {
        await apiRequest('/documents', {
            method: 'POST',
            body: JSON.stringify({ filename, content })
        });
        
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
    state.currentResults = null;
    elements.resultsSection.classList.remove('active');
    elements.searchInput.value = '';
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
    const icons = {
        success: '✅',
        error: '❌',
        warning: '⚠️',
        info: 'ℹ️'
    };
    
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span class="toast-icon">${icons[type]}</span>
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

// Expose functions globally for inline event handlers
window.viewDocument = viewDocument;