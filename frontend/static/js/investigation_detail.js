/* Live WebSocket/Polling Progress + Forensic Visualizations + Results Rendering */
document.addEventListener("DOMContentLoaded", () => {
    const root = document.getElementById("investigation-root");
    if (!root) return;
    const invId = root.dataset.investigationId;
    let pollTimer = null;
    let indicatorChartInstance = null;
    let currentEvidenceId = null;

    // Tab switching
    document.querySelectorAll("#findings-tabs .tab-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            document.querySelectorAll("#findings-tabs .tab-btn").forEach(b => b.classList.remove("active"));
            document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
            btn.classList.add("active");
            const panel = document.getElementById(btn.dataset.tab);
            if (panel) panel.classList.add("active");
        });
    });

    function renderAgentCards(agents) {
        const grid = document.getElementById("agent-pipeline-grid");
        grid.innerHTML = (agents || []).map(a => `
            <div class="agent-card ${a.status === 'running' ? 'running' : ''}">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; margin-bottom:0.45rem;">
                    <strong style="font-size:0.88rem;">${window.TruthTrace.escapeHtml(a.display_name)}</strong>
                    <span class="badge badge-${a.status}">${a.status.replace('_', ' ')}</span>
                </div>
                <p style="font-size:0.8rem; color:var(--text-secondary); min-height:2.4rem;">
                        ${window.TruthTrace.escapeHtml(
                            a.status === 'running'
                                ? 'Analyzing evidence...'
                                : a.status === 'pending'
                                    ? 'Waiting in the investigation queue...'
                                    : (a.summary || '-')
                        )}
                </p>
                <div style="font-size:0.75rem; color:var(--text-muted); margin-top:0.4rem;">
                    ${a.duration_ms ? `Duration: ${a.duration_ms} ms` : ''}
                    ${a.confidence_level ? ` | Confidence: ${a.confidence_level}` : ''}
                </div>
            </div>
        `).join("");
    }

    async function loadFullDetail() {
        const data = await window.TruthTrace.apiFetch(`/api/investigations/${invId}`);
        document.getElementById("inv-title").textContent = data.title;
        currentEvidenceId = data.evidence ? data.evidence.id : null;

        const pill = document.getElementById("live-status-pill");
        pill.className = `badge badge-${data.status}`;
        pill.textContent = data.job_status === "queued" && data.status === "pending"
            ? "queued"
            : data.status.replace("_", " ");

        const ev = data.evidence;
        document.getElementById("inv-meta-strip").innerHTML = `
            <span class="badge badge-${data.status}">${data.job_status === "queued" && data.status === "pending" ? "queued" : data.status.replace('_', ' ')}</span>
            <span class="badge badge-neutral">${data.media_type}</span>
            ${ev ? `<span class="badge badge-${ev.integrity_status}">Integrity: ${ev.integrity_status}</span>` : ''}
            ${ev ? `<span style="font-size:0.82rem; color:var(--text-secondary);">File: <strong>${window.TruthTrace.escapeHtml(ev.original_filename)}</strong> (${window.TruthTrace.formatBytes(ev.file_size_bytes)})</span>` : ''}
            ${ev ? `<span style="font-size:0.82rem; color:var(--text-secondary);">SHA-256: <span class="mono">${ev.sha256_hash}</span></span>` : ''}
        `;

        renderAgentCards(data.agents);
        renderMediaAndVisuals(data);
        renderAssessment(data);
        renderTabs(data);
        return data.status;
    }

    function renderMediaAndVisuals(data) {
        const box = document.getElementById("media-viewer-box");
        const mediaUrl = `/api/investigations/${invId}/media`;
        const agentMap = Object.fromEntries((data.agents || []).map(a => [a.agent_name, a]));
        const imgArts = (agentMap.image_forensics?.output_json?.artifacts) || {};
        const audArts = (agentMap.audio_forensics?.output_json?.artifacts) || {};

        let html = "";
        if (data.media_type === "image") {
            const previewSrc = imgArts.preview_path || mediaUrl;
            html += `<div class="grid-2" style="margin-bottom:0.75rem;">
                <div>
                    <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:0.35rem;">Original Evidence Preview</div>
                    <img class="media-preview" src="${previewSrc}" alt="Evidence preview">
                </div>
                ${imgArts.ela_path ? `
                <div>
                    <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:0.35rem;">Error Level Analysis (Investigative Only)</div>
                    <img class="media-preview" src="${imgArts.ela_path}" alt="ELA visualization">
                </div>` : ''}
            </div>`;
            if (imgArts.lsb_path || imgArts.suspicious_regions_path) {
                html += `<div class="grid-2" style="margin-top:0.75rem;">
                    ${imgArts.lsb_path ? `
                    <div>
                        <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:0.35rem;">LSB Bit-Plane Screening (Investigative Only)</div>
                        <img class="media-preview" src="${imgArts.lsb_path}" alt="LSB bit-plane visualization">
                    </div>` : ''}
                    ${imgArts.suspicious_regions_path ? `
                    <div>
                        <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:0.35rem;">Copy-Move / Region Overlay</div>
                        <img class="media-preview" src="${imgArts.suspicious_regions_path}" alt="Suspicious regions">
                    </div>` : ''}
                </div>`;
            }
        } else if (data.media_type === "video") {
            html += `<video class="media-preview" controls src="${mediaUrl}" style="width:100%; margin-bottom:0.9rem;"></video>`;
            const frames = imgArts.frame_findings || [];
            if (frames.length) {
                html += `<div style="font-size:0.84rem; font-weight:600; margin-bottom:0.5rem;">Sampled Video Frames (${frames.length})</div>
                <div class="frame-gallery">
                    ${frames.map(f => `
                        <div class="frame-item">
                            <img src="${f.thumbnail_path || f.frame_path}" alt="Frame ${f.frame_index}">
                            <div><strong>Frame #${f.frame_index}</strong> (${f.timestamp_seconds ?? '-'}s)</div>
                            <div style="color:var(--text-muted);">ELA: ${f.ela_mean} | Indicators: ${f.indicator_count}</div>
                        </div>
                    `).join("")}
                </div>`;
            }
            if (audArts.waveform_path) {
                html += `<div style="margin-top:0.9rem;">
                    <div style="font-size:0.82rem; color:var(--text-secondary); margin-bottom:0.3rem;">Extracted Audio Waveform &amp; Spectrogram</div>
                    <img class="media-preview" src="${audArts.waveform_path}" alt="Waveform" style="margin-bottom:0.5rem;">
                    ${audArts.spectrogram_path ? `<img class="media-preview" src="${audArts.spectrogram_path}" alt="Spectrogram">` : ''}
                </div>`;
            }
        } else if (data.media_type === "audio") {
            html += `<audio controls src="${mediaUrl}" style="width:100%; margin-bottom:0.85rem;"></audio>`;
            if (audArts.waveform_path) {
                html += `<img class="media-preview" src="${audArts.waveform_path}" alt="Audio waveform" style="margin-bottom:0.6rem;">`;
            }
            if (audArts.spectrogram_path) {
                html += `<img class="media-preview" src="${audArts.spectrogram_path}" alt="Audio spectrogram">`;
            }
        }
        box.innerHTML = html || '<p style="color:var(--text-secondary);">No preview available.</p>';
    }

    function renderAssessment(data) {
        const box = document.getElementById("assessment-box");
        const synth = data.synthesis_payload || {};
        const score = data.confidence_score !== null && data.confidence_score !== undefined
            ? `${Math.round(data.confidence_score * 100)}%`
            : "N/A";

        box.innerHTML = `
            <div style="display:flex; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.75rem;">
                <span class="badge badge-${data.confidence_level || 'neutral'}">Confidence: ${data.confidence_level || 'N/A'} (${score})</span>
                <span class="badge badge-info">Assessment: ${(data.overall_assessment || 'pending').replace(/_/g, ' ')}</span>
                <span class="badge ${data.ai_synthesis_available ? 'badge-online' : 'badge-pending'}">
                    ${data.ai_synthesis_available
                        ? `Ollama used: ${window.TruthTrace.escapeHtml(data.ollama_model_used || 'model unavailable')}`
                        : synth.ollama_attempted_model
                            ? `Ollama attempted: ${window.TruthTrace.escapeHtml(synth.ollama_attempted_model)}; fallback used`
                            : 'Non-LLM Fallback'}
                </span>
            </div>
            ${!data.ai_synthesis_available && synth.ollama_generation_error
                ? `<p class="alert alert-warning" style="font-size:0.82rem;">Ollama synthesis did not complete: ${window.TruthTrace.escapeHtml(synth.ollama_generation_error)}</p>`
                : ''}
            <p style="font-size:0.92rem; color:var(--text-primary); margin-bottom:0.75rem;">
                ${window.TruthTrace.escapeHtml(data.summary_text || 'Processing modules...')}
            </p>
            ${data.job_error
                ? `<p class="alert alert-warning" style="font-size:0.82rem;">Background job error: ${window.TruthTrace.escapeHtml(data.job_error)}</p>`
                : ''}
            <div style="font-size:0.83rem; color:var(--text-secondary);">
                Total Technical Indicators Flagged: <strong>${data.suspicious_indicator_count}</strong>
            </div>
        `;

        // Chart.js indicator count per module
        const agentMap = Object.fromEntries((data.agents || []).map(a => [a.agent_name, a]));
        const counts = [
            (agentMap.image_forensics?.output_json?.indicators || []).length,
            (agentMap.audio_forensics?.output_json?.indicators || []).length,
            (agentMap.metadata_analysis?.output_json?.indicators || []).length,
            (agentMap.source_verification?.output_json?.indicators || []).length,
        ];
        const canvas = document.getElementById("indicatorChart");
        if (canvas && typeof Chart !== "undefined") {
            if (indicatorChartInstance) indicatorChartInstance.destroy();
            indicatorChartInstance = new Chart(canvas, {
                type: "bar",
                data: {
                    labels: ["Image", "Audio", "Metadata", "Sources"],
                    datasets: [{
                        label: "Technical Indicators",
                        data: counts,
                        backgroundColor: ["#06b6d4", "#3b82f6", "#f59e0b", "#10b981"],
                        borderRadius: 6,
                    }],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { color: "#cbd5e1" }, grid: { color: "#1e293b" } },
                        y: { beginAtZero: true, ticks: { stepSize: 1, color: "#cbd5e1" }, grid: { color: "#1e293b" } },
                    },
                },
            });
        }
    }

    function renderListSection(title, items) {
        if (!items || !items.length) return "";
        return `
            <h4 style="margin:0.85rem 0 0.4rem; color:var(--cyan); font-size:0.9rem;">${title}</h4>
            <ul class="bullet-list">${items.map(i => `<li>${window.TruthTrace.escapeHtml(typeof i === 'string' ? i : JSON.stringify(i))}</li>`).join("")}</ul>
        `;
    }

    function renderKeyValueTable(title, obj) {
        const entries = Object.entries(obj || {}).filter(([, v]) => v !== null && v !== undefined && v !== "" && typeof v !== "object");
        if (!entries.length) return "";
        return `
            <h4 style="margin:0.85rem 0 0.4rem; color:var(--cyan); font-size:0.9rem;">${title}</h4>
            <div class="table-wrap">
                <table>
                    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
                    <tbody>
                        ${entries.map(([k, v]) => `
                            <tr>
                                <td><strong>${window.TruthTrace.escapeHtml(k.replace(/_/g, " "))}</strong></td>
                                <td class="mono">${window.TruthTrace.escapeHtml(String(v))}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>
        `;
    }

    function renderFormattedMeasurements(agentName, meas) {
        if (!meas || !Object.keys(meas).length) return "";
        let html = "";

        if (agentName === "image_forensics") {
            html += renderKeyValueTable("Image & Signal Measurements", meas);
            if (meas.hashes && Object.keys(meas.hashes).length) {
                html += renderKeyValueTable("Perceptual Hashes", meas.hashes);
            }
            if (Array.isArray(meas.suspicious_regions) && meas.suspicious_regions.length) {
                html += `
                    <h4 style="margin:0.85rem 0 0.4rem; color:var(--cyan); font-size:0.9rem;">Flagged Regions</h4>
                    <div class="table-wrap"><table>
                        <thead><tr><th>Region (x, y, w, h)</th><th>Score</th><th>Reason</th></tr></thead>
                        <tbody>
                            ${meas.suspicious_regions.map(r => `
                                <tr>
                                    <td class="mono">${r.x}, ${r.y}, ${r.width}x${r.height}</td>
                                    <td>${window.TruthTrace.escapeHtml(r.score)}</td>
                                    <td>${window.TruthTrace.escapeHtml(r.reason)}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table></div>
                `;
            }
        } else if (agentName === "audio_forensics") {
            html += renderKeyValueTable("Audio Signal Measurements", meas);
            if (meas.transcription) {
                html += `
                    <h4 style="margin:0.85rem 0 0.4rem; color:var(--cyan); font-size:0.9rem;">Local Speech Transcription</h4>
                    <div class="card" style="background:var(--bg-secondary); padding:0.75rem;">
                        ${meas.transcription.available
                            ? `<p>${window.TruthTrace.escapeHtml(meas.transcription.text || "(empty)")}</p>`
                            : `<p style="color:var(--text-secondary);">${window.TruthTrace.escapeHtml(meas.transcription.reason || "Not available")}</p>`}
                    </div>
                `;
            }
        } else if (agentName === "metadata_analysis") {
            html += renderKeyValueTable("File & Container Summary", meas);
            if (meas.codec_info) {
                html += renderKeyValueTable("Codec & Probe Backend", meas.codec_info);
                if (Array.isArray(meas.codec_info.streams) && meas.codec_info.streams.length) {
                    html += `
                        <h4 style="margin:0.85rem 0 0.4rem; color:var(--cyan); font-size:0.9rem;">Media Streams</h4>
                        <div class="table-wrap"><table>
                            <thead><tr><th>Index</th><th>Type</th><th>Codec</th><th>Details</th></tr></thead>
                            <tbody>
                                ${meas.codec_info.streams.map(s => `
                                    <tr>
                                        <td>${s.index ?? "-"}</td>
                                        <td>${window.TruthTrace.escapeHtml(s.codec_type || "-")}</td>
                                        <td class="mono">${window.TruthTrace.escapeHtml(s.codec_name || "-")}</td>
                                        <td class="mono">${window.TruthTrace.escapeHtml(s.resolution || (s.sample_rate ? `${s.sample_rate} Hz, ${s.channels} ch` : "-"))}</td>
                                    </tr>
                                `).join("")}
                            </tbody>
                        </table></div>
                    `;
                }
            }
        } else if (agentName === "source_verification") {
            html += renderKeyValueTable("Source Verification Counts", meas);
        }

        html += `
            <details style="margin-top:0.9rem;">
                <summary style="cursor:pointer; color:var(--text-secondary); font-size:0.83rem;">View Raw Technical JSON</summary>
                <pre class="mono" style="margin-top:0.5rem; background:var(--bg-secondary); padding:0.85rem; border-radius:8px; overflow:auto; max-height:300px;">${window.TruthTrace.escapeHtml(JSON.stringify(meas, null, 2))}</pre>
            </details>
        `;
        return html;
    }

    function renderGenericModuleTab(mod) {
        if (!mod) return '<p style="color:var(--text-secondary);">Module data unavailable.</p>';
        if (mod.status === "pending" || mod.status === "running") {
            return `<p style="color:var(--text-secondary);">${mod.status === "pending" ? "Queued for analysis." : "Analysis is running."} Previous output is not presented as current findings.</p>`;
        }
        const out = mod.output_json || {};
        const meas = out.measurements || {};
        return `
            <p style="margin-bottom:0.65rem;"><strong>Summary:</strong> ${window.TruthTrace.escapeHtml(mod.summary || '-')}</p>
            ${mod.error_message ? `<div class="alert alert-warning">${window.TruthTrace.escapeHtml(mod.error_message)}</div>` : ''}
            ${renderListSection("Technical Observations", out.observations)}
            ${renderListSection("Flagged Indicators (Non-Conclusive)", (out.indicators || []).map(ind => `[${ind.type}] (${ind.severity}) ${ind.description}`))}
            ${renderListSection("Limitations & Uncertainty", out.limitations)}
            ${renderFormattedMeasurements(mod.agent_name, meas)}
        `;
    }

    function renderTabs(data) {
        const agentMap = Object.fromEntries((data.agents || []).map(a => [a.agent_name, a]));
        const synth = data.synthesis_payload || {};
        const synthModule = agentMap.evidence_synthesizer;

        document.getElementById("tab-synthesis").innerHTML = `
            ${synthModule && ["pending", "running"].includes(synthModule.status)
                ? `<p style="color:var(--text-secondary);">Synthesis ${synthModule.status === "pending" ? "is queued." : "is running."} Previous synthesis is not presented as current.</p>`
                : `
            ${renderListSection("Observed Facts (From Forensic Modules)", synth.observed_facts)}
            ${renderListSection("AI Interpretations (Local Ollama Assessment)", synth.ai_interpretations)}
            ${renderListSection("Supporting / Agreements", synth.agreements)}
            ${renderListSection("Contradictory Evidence / Conflicts", synth.contradictions)}
            ${renderListSection("Missing Evidence", synth.missing_evidence)}
            ${renderListSection("Limitations", synth.limitations)}
            ${renderListSection("Recommended Next Investigative Steps", synth.recommended_next_steps)}
            `}
        ` || '<p style="color:var(--text-secondary);">Synthesis pending...</p>';

        document.getElementById("tab-image").innerHTML = renderGenericModuleTab(agentMap.image_forensics);
        document.getElementById("tab-audio").innerHTML = renderGenericModuleTab(agentMap.audio_forensics);

        const metaRec = (data.metadata_records || [])[0];
        let metaHtml = renderGenericModuleTab(agentMap.metadata_analysis);
        if (metaRec) {
            if (data.media_type === "image" && (!metaRec.exif_data || !Object.keys(metaRec.exif_data).length)) {
                const extractionErrors = agentMap.metadata_analysis?.output_json?.measurements?.extraction_errors || [];
                metaHtml += extractionErrors.length
                    ? `<p style="color:var(--text-secondary);">EXIF extraction was incomplete; review the warnings above. No conclusion can be drawn from missing tags.</p>`
                    : `<p style="color:var(--text-secondary);">Metadata analysis completed; no EXIF tags were present. Messaging apps and social platforms commonly remove EXIF. File format, dimensions, and hash results are shown above.</p>`;
            } else if (metaRec.exif_data && Object.keys(metaRec.exif_data).length) {
                metaHtml += `<h4 style="margin:0.9rem 0 0.4rem; color:var(--cyan);">Extracted EXIF Tags</h4>
                <div class="table-wrap"><table><thead><tr><th>Tag</th><th>Value</th></tr></thead><tbody>
                    ${Object.entries(metaRec.exif_data).map(([k, v]) => `<tr><td>${window.TruthTrace.escapeHtml(k)}</td><td class="mono">${window.TruthTrace.escapeHtml(v)}</td></tr>`).join("")}
                </tbody></table></div>`;
            }
        }
        document.getElementById("tab-metadata").innerHTML = metaHtml;

        let srcHtml = renderGenericModuleTab(agentMap.source_verification);
        if (data.source_records && data.source_records.length) {
            srcHtml += `<h4 style="margin:0.9rem 0 0.4rem; color:var(--cyan);">Retrieved Sources (Automated Cue Review)</h4>
            <p style="color:var(--text-secondary); font-size:0.85rem;">Supporting or contradicting labels are based on keyword and sentence cues; review the linked source yourself. They are not fact-check conclusions.</p>
            <div class="table-wrap"><table><thead><tr><th>URL</th><th>Fetch Status</th><th>Text-Cue Label</th><th>Title &amp; Reliability</th></tr></thead><tbody>
                ${data.source_records.map(s => `
                    <tr>
                        <td class="mono"><a href="${window.TruthTrace.escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">${window.TruthTrace.escapeHtml(s.url)}</a></td>
                        <td><span class="badge badge-${s.fetch_status === 'fetched' ? 'completed' : 'failed'}">${s.fetch_status}</span></td>
                        <td><span class="badge badge-neutral">${s.stance === 'supporting' ? 'Supporting cue' : s.stance === 'contradicting' ? 'Contradicting cue' : window.TruthTrace.escapeHtml(s.stance)}</span></td>
                        <td><strong>${window.TruthTrace.escapeHtml(s.page_title || '-')}</strong><br><small style="color:var(--text-secondary);">${window.TruthTrace.escapeHtml(s.reliability_note || '')}</small></td>
                    </tr>
                `).join("")}
            </tbody></table></div>`;
        }
        document.getElementById("tab-sources").innerHTML = srcHtml;

        document.getElementById("tab-custody").innerHTML = `
            <div class="table-wrap"><table><thead><tr><th>Timestamp (UTC)</th><th>Event</th><th>Actor</th><th>Details</th></tr></thead><tbody>
                ${(data.audit_logs || []).map(l => `
                    <tr>
                        <td>${window.TruthTrace.formatDate(l.created_at)}</td>
                        <td><span class="badge badge-info">${window.TruthTrace.escapeHtml(l.event_type)}</span></td>
                        <td>${window.TruthTrace.escapeHtml(l.actor)}</td>
                        <td class="mono">${window.TruthTrace.escapeHtml(JSON.stringify(l.details || {}))}</td>
                    </tr>
                `).join("")}
            </tbody></table></div>
        `;
    }

    function startLiveMonitoring() {
        const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
        let finished = false;
        // Always run polling fallback alongside WebSocket so initial uploads never stall
        startPollingFallback();
        try {
            const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/investigations/${invId}`);
            ws.onmessage = async (event) => {
                const payload = JSON.parse(event.data);
                if (payload.agents) renderAgentCards(payload.agents);
                if (["completed", "partially_completed", "failed"].includes(payload.status)) {
                    finished = true;
                    if (pollTimer) {
                        clearInterval(pollTimer);
                        pollTimer = null;
                    }
                    await loadFullDetail();
                    ws.close();
                }
            };
            ws.onerror = () => startPollingFallback();
            ws.onclose = () => {
                if (!finished) startPollingFallback();
            };
        } catch (_) {
            startPollingFallback();
        }
    }

    function startPollingFallback() {
        if (pollTimer) return;
        pollTimer = setInterval(async () => {
            try {
                const prog = await window.TruthTrace.apiFetch(`/api/investigations/${invId}/progress`);
                renderAgentCards(prog.agents);
                if (["completed", "partially_completed", "failed"].includes(prog.status)) {
                    clearInterval(pollTimer);
                    pollTimer = null;
                    await loadFullDetail();
                }
            } catch (_) {}
        }, 1200);
    }

    document.getElementById("verify-integrity-btn").addEventListener("click", async () => {
        if (!currentEvidenceId) return;
        const res = await window.TruthTrace.apiFetch(`/api/vault/${currentEvidenceId}/verify`, { method: "POST" });
        const banner = document.getElementById("integrity-banner");
        banner.style.display = "block";
        banner.className = `alert ${res.match ? 'alert-info' : 'alert-warning'}`;
        banner.innerHTML = `<strong>Integrity Check (${res.integrity_status.toUpperCase()}):</strong> Expected <span class="mono">${res.expected_sha256}</span> | Actual <span class="mono">${res.actual_sha256 || 'MISSING'}</span>`;
        loadFullDetail();
    });

    document.getElementById("rerun-btn").addEventListener("click", async () => {
        await window.TruthTrace.apiFetch(`/api/investigations/${invId}/rerun`, { method: "POST" });
        await loadFullDetail();
        startLiveMonitoring();
    });

    loadFullDetail().then((status) => {
        if (!["completed", "partially_completed", "failed"].includes(status)) {
            startLiveMonitoring();
        }
    });
});
