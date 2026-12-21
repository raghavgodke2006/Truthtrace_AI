/* Shared TruthTrace AI frontend utilities */
window.TruthTrace = (() => {
    async function apiFetch(url, options = {}) {
        const res = await fetch(url, options);
        if (!res.ok) {
            let errMsg = `HTTP ${res.status}`;
            try {
                const payload = await res.json();
                errMsg = payload.detail || payload.error || errMsg;
            } catch (_) {}
            throw new Error(errMsg);
        }
        return res.json();
    }

    function escapeHtml(str) {
        if (str === null || str === undefined) return "";
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function formatBytes(bytes) {
        if (!bytes && bytes !== 0) return "-";
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function formatDate(isoStr) {
        if (!isoStr) return "-";
        const d = new Date(isoStr);
        if (Number.isNaN(d.getTime())) return isoStr;
        return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
    }

    async function refreshOllamaBadge() {
        try {
            const health = await apiFetch("/api/system/health");
            const ol = health.ollama;
            const sidebarEl = document.getElementById("sidebar-ollama-status");
            const topbarPill = document.getElementById("topbar-ollama-pill");
            if (ol.connected && ol.model_available) {
                const activeModel = ol.active_model || ol.configured_model;
                if (sidebarEl) sidebarEl.innerHTML = `<span class="badge badge-online">${escapeHtml(activeModel)}</span>`;
                if (topbarPill) {
                    topbarPill.className = "badge badge-online";
                    topbarPill.textContent = `Ollama: ${activeModel}`;
                }
            } else if (ol.connected) {
                if (sidebarEl) sidebarEl.innerHTML = `<span class="badge badge-pending">Model Missing</span>`;
                if (topbarPill) {
                    topbarPill.className = "badge badge-pending";
                    topbarPill.textContent = `Ollama: pull ${ol.configured_model}`;
                }
            } else {
                if (sidebarEl) sidebarEl.innerHTML = `<span class="badge badge-offline">Offline</span>`;
                if (topbarPill) {
                    topbarPill.className = "badge badge-offline";
                    topbarPill.textContent = "Ollama: offline";
                }
            }
            return health;
        } catch (_) {
            return null;
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        const toggle = document.getElementById("mobile-menu-toggle");
        const sidebar = document.getElementById("sidebar");
        if (toggle && sidebar) {
            toggle.addEventListener("click", () => sidebar.classList.toggle("open"));
        }
        refreshOllamaBadge();
    });

    return { apiFetch, escapeHtml, formatBytes, formatDate, refreshOllamaBadge };
})();
