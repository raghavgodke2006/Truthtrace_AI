/* Dashboard KPIs, Chart.js distribution, module activity, and recent investigations */
document.addEventListener("DOMContentLoaded", async () => {
    let mediaChartInstance = null;

    async function loadDashboard() {
        try {
            const data = await window.TruthTrace.apiFetch("/api/system/dashboard");
            document.getElementById("kpi-total").textContent = data.kpis.total_investigations;
            document.getElementById("kpi-files").textContent = data.kpis.total_files;
            document.getElementById("kpi-completed").textContent = data.kpis.completed_investigations;
            document.getElementById("kpi-pending").textContent = data.kpis.pending_investigations;
            document.getElementById("kpi-suspicious").textContent = data.kpis.suspicious_findings;

            const ol = data.ollama;
            const warnBanner = document.getElementById("ollama-warning-banner");
            if (!ol.connected || !ol.model_available) {
                warnBanner.style.display = "block";
                warnBanner.innerHTML = `
                    <strong>Local AI Notice:</strong> ${window.TruthTrace.escapeHtml(ol.error || "Ollama unavailable")}.
                    Technical forensic modules (Image, Audio, Metadata, Source) still run normally; AI narrative synthesis will fall back to deterministic reporting.
                    Visit <a href="/settings">Settings</a> for setup instructions.
                `;
            } else {
                warnBanner.style.display = "none";
            }

            // Module activity summary
            const names = {
                image_forensics: "Module 1: Image Forensics",
                audio_forensics: "Module 2: Audio Forensics",
                metadata_analysis: "Module 3: Metadata Analysis",
                source_verification: "Module 4: Source Verification",
                evidence_synthesizer: "Module 5: Evidence Synthesizer",
            };
            const agentBox = document.getElementById("agent-activity-list");
            agentBox.innerHTML = Object.entries(names).map(([key, label]) => {
                const st = data.agent_activity[key] || { latest_status: "idle", running_count: 0, completed_count: 0 };
                return `
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:0.55rem 0; border-bottom:1px solid var(--border-subtle);">
                        <div>
                            <div style="font-weight:600; font-size:0.9rem;">${label}</div>
                            <small style="color:var(--text-muted);">Completed runs: ${st.completed_count}</small>
                        </div>
                        <span class="badge badge-${st.latest_status === 'idle' ? 'neutral' : st.latest_status}">${st.latest_status}</span>
                    </div>
                `;
            }).join("");

            // Recent investigations table
            const tbody = document.getElementById("recent-investigations-body");
            if (!data.recent_investigations.length) {
                tbody.innerHTML = '<tr><td colspan="7" style="color:var(--text-secondary);">No investigations yet. Click "+ New Investigation" to upload suspicious media.</td></tr>';
            } else {
                tbody.innerHTML = data.recent_investigations.map(inv => `
                    <tr>
                        <td><strong>${window.TruthTrace.escapeHtml(inv.title)}</strong></td>
                        <td><span class="badge badge-neutral">${inv.media_type}</span></td>
                        <td><span class="badge badge-${inv.status}">${inv.status.replace('_', ' ')}</span></td>
                        <td>${window.TruthTrace.escapeHtml((inv.overall_assessment || 'pending').replace(/_/g, ' '))}</td>
                        <td>${inv.suspicious_indicator_count}</td>
                        <td>${window.TruthTrace.formatDate(inv.created_at)}</td>
                        <td><a class="btn btn-sm" href="/investigations/${inv.id}">Inspect</a></td>
                    </tr>
                `).join("");
            }

            // Chart.js Media Breakdown
            const canvas = document.getElementById("mediaChart");
            if (canvas && typeof Chart !== "undefined") {
                if (mediaChartInstance) mediaChartInstance.destroy();
                mediaChartInstance = new Chart(canvas, {
                    type: "doughnut",
                    data: {
                        labels: ["Images", "Videos", "Audio"],
                        datasets: [{
                            data: [data.media_counts.image, data.media_counts.video, data.media_counts.audio],
                            backgroundColor: ["#06b6d4", "#3b82f6", "#10b981"],
                            borderColor: "#0f172a",
                            borderWidth: 2,
                        }],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { position: "bottom", labels: { color: "#cbd5e1" } },
                        },
                    },
                });
            }
        } catch (err) {
            console.error("Dashboard load error:", err);
        }
    }

    loadDashboard();
});
