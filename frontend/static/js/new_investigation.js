/* Drag-and-drop file selection, pre-upload preview, and investigation submission */
document.addEventListener("DOMContentLoaded", () => {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const previewBox = document.getElementById("file-preview-box");
    const form = document.getElementById("new-investigation-form");
    const submitBtn = document.getElementById("submit-btn");
    const statusText = document.getElementById("submit-status");
    const errorBox = document.getElementById("upload-error");
    const maxUploadBytes = Number(form.dataset.maxUploadBytes || 0);

    let selectedFile = null;

    function showSelectedFile(file) {
        selectedFile = file;
        if (!file) {
            previewBox.style.display = "none";
            return;
        }
        previewBox.style.display = "block";
        previewBox.innerHTML = `
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <strong>Selected Evidence:</strong> ${window.TruthTrace.escapeHtml(file.name)}<br>
                    <small style="color:var(--text-secondary);">Type: ${window.TruthTrace.escapeHtml(file.type || 'unknown')} | Size: ${window.TruthTrace.formatBytes(file.size)}</small>
                </div>
                <span class="badge badge-info">Ready for Hashing</span>
            </div>
        `;
    }

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            showSelectedFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files.length > 0) {
            showSelectedFile(fileInput.files[0]);
        }
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        errorBox.style.display = "none";

        if (!selectedFile) {
            errorBox.style.display = "block";
            errorBox.textContent = "Please select or drop an image, video, or audio file first.";
            return;
        }
        if (maxUploadBytes > 0 && selectedFile.size > maxUploadBytes) {
            errorBox.style.display = "block";
            errorBox.textContent = `This file is larger than the ${window.TruthTrace.formatBytes(maxUploadBytes)} upload limit. The limit can be adjusted in the application configuration.`;
            return;
        }

        const fd = new FormData();
        fd.append("file", selectedFile);
        fd.append("title", document.getElementById("title").value.trim());
        fd.append("description", document.getElementById("description").value.trim());
        fd.append("claims_text", document.getElementById("claims_text").value.trim());
        fd.append("urls_text", document.getElementById("urls_text").value.trim());

        submitBtn.disabled = true;
        statusText.textContent = "Uploading, preserving immutable copy, computing SHA-256, and launching analysis modules...";

        try {
            const res = await window.TruthTrace.apiFetch("/api/investigations", {
                method: "POST",
                body: fd,
            });
            window.location.href = `/investigations/${res.investigation_id}`;
        } catch (err) {
            errorBox.style.display = "block";
            errorBox.textContent = err.message;
            submitBtn.disabled = false;
            statusText.textContent = "";
        }
    });
});
