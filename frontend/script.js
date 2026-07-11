const jdText = document.getElementById('jd-text');
const jdFile = document.getElementById('jd-file');
const jdFileName = document.getElementById('jd-file-name');
const dropzone = document.getElementById('dropzone');
const resumeInput = document.getElementById('resume-files');
const fileList = document.getElementById('file-list');
const runBtn = document.getElementById('run-btn');
const runStatus = document.getElementById('run-status');
const resultsSection = document.getElementById('results-section');
const resultsSub = document.getElementById('results-sub');
const ticketsEl = document.getElementById('tickets');
const modeOpts = document.querySelectorAll('.mode-opt');
const groqKeyRow = document.getElementById('groq-key-row');
const groqKeyInput = document.getElementById('groq-key');

let selectedFiles = [];
let selectedMode = 'fast';

modeOpts.forEach(btn => {
  btn.addEventListener('click', () => {
    modeOpts.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedMode = btn.dataset.mode;
    groqKeyRow.classList.toggle('hidden', selectedMode === 'fast');
  });
});

jdFile.addEventListener('change', () => {
  jdFileName.textContent = jdFile.files[0] ? jdFile.files[0].name : '';
});

dropzone.addEventListener('click', () => resumeInput.click());
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag-over'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag-over');
  addFiles(e.dataTransfer.files);
});
resumeInput.addEventListener('change', () => addFiles(resumeInput.files));

function addFiles(fileListObj) {
  for (const f of fileListObj) {
    if (!selectedFiles.some(existing => existing.name === f.name && existing.size === f.size)) {
      selectedFiles.push(f);
    }
  }
  renderFileList();
}

function renderFileList() {
  fileList.innerHTML = '';
  selectedFiles.forEach((f, i) => {
    const li = document.createElement('li');
    const sizeKb = (f.size / 1024).toFixed(0);
    li.innerHTML = `<span>${escapeHtml(f.name)} · ${sizeKb} KB</span>`;
    const btn = document.createElement('button');
    btn.textContent = '✕';
    btn.title = 'Remove';
    btn.addEventListener('click', () => { selectedFiles.splice(i, 1); renderFileList(); });
    li.appendChild(btn);
    fileList.appendChild(li);
  });
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

runBtn.addEventListener('click', async () => {
  runStatus.classList.remove('error');
  if (!jdText.value.trim() && !jdFile.files[0]) {
    runStatus.textContent = 'Add a job description first.';
    runStatus.classList.add('error');
    return;
  }
  if (selectedFiles.length === 0) {
    runStatus.textContent = 'Add at least one resume.';
    runStatus.classList.add('error');
    return;
  }

  if (selectedMode !== 'fast' && !groqKeyInput.value.trim()) {
    const modeLabel = selectedMode === 'deep' ? 'Deep' : 'Hybrid';
    runStatus.textContent = `Add a Groq API key for ${modeLabel} mode, or switch to Fast.`;
    runStatus.classList.add('error');
    return;
  }

  runBtn.disabled = true;
  const messagesByMode = {
    deep: ['Reading résumés…', 'Retrieving relevant excerpts…', 'Asking Groq to judge fit…', 'Ranking the shortlist…'],
    hybrid: ['Reading résumés…', 'Running Fast pass…', 'Running Deep pass (Groq)…', 'Blending both scores…', 'Ranking the shortlist…'],
    fast: ['Reading résumés…', 'Extracting skills & experience…', 'Scoring against the JD…', 'Ranking the shortlist…'],
  };
  const messages = messagesByMode[selectedMode];
  let mi = 0;
  runStatus.textContent = messages[0];
  const interval = setInterval(() => { mi = (mi + 1) % messages.length; runStatus.textContent = messages[mi]; }, 900);

  const form = new FormData();
  form.append('jd_text', jdText.value.trim());
  form.append('mode', selectedMode);
  if (selectedMode !== 'fast') form.append('groq_api_key', groqKeyInput.value.trim());
  if (jdFile.files[0]) form.append('jd_file', jdFile.files[0]);
  selectedFiles.forEach(f => form.append('resumes', f));

  try {
    const res = await fetch('/api/screen', { method: 'POST', body: form });
    const data = await res.json();
    clearInterval(interval);
    runBtn.disabled = false;

    if (!res.ok) {
      runStatus.textContent = data.error || 'Something went wrong.';
      runStatus.classList.add('error');
      return;
    }

    const modeLabels = { deep: 'Deep · RAG + Groq', hybrid: 'Hybrid · Fast + Deep blended', fast: 'Fast · TF-IDF' };
    runStatus.textContent = `Done — ranked ${data.count} candidate${data.count === 1 ? '' : 's'} (${modeLabels[data.mode] || data.mode}).`;
    if (data.skipped && data.skipped.length) {
      runStatus.textContent += ` (skipped ${data.skipped.length}: ${data.skipped.join(', ')})`;
    }
    renderResults(data.results);
  } catch (err) {
    clearInterval(interval);
    runBtn.disabled = false;
    runStatus.textContent = 'Network error — is the server running?';
    runStatus.classList.add('error');
  }
});

function renderResults(results) {
  resultsSection.classList.remove('hidden');
  resultsSub.textContent = `${results.length} candidates, sorted best match first.`;
  ticketsEl.innerHTML = '';

  results.forEach((r, idx) => {
    const ticket = document.createElement('div');
    ticket.className = 'ticket' + (idx < 3 ? ' top' : '');
    ticket.style.animationDelay = `${idx * 40}ms`;

    const matchedChips = r.matched_skills.slice(0, 8).map(s => `<span class="chip">${escapeHtml(s)}</span>`).join('');
    const missingChips = r.missing_skills.slice(0, 8).map(s => `<span class="chip missing">${escapeHtml(s)}</span>`).join('');
    const hybridBreakdown = (r.mode === 'hybrid' && r.deep_score !== null && r.deep_score !== undefined)
      ? `<p class="hybrid-breakdown">Fast: <strong>${r.fast_score}%</strong> &nbsp;·&nbsp; Deep: <strong>${r.deep_score}%</strong>${r.deep_error ? ' <span class="deep-flag">(deep mode errored for this candidate)</span>' : ''}</p>`
      : '';

    ticket.innerHTML = `
      <div class="ticket-stub">
        <div class="ticket-rank-label">RANK</div>
        <div class="ticket-rank-num">${r.rank}</div>
      </div>
      <div class="ticket-body">
        <div class="ticket-top-row">
          <div>
            <p class="ticket-name">${escapeHtml(r.name)}</p>
            <p class="ticket-file">${escapeHtml(r.file)}</p>
          </div>
          <div class="score-badge">${r.overall_score}<span class="pct">%</span></div>
        </div>
        <div class="meter-row">
          <div class="meter">
            <div class="meter-label">Similarity</div>
            <div class="meter-track"><div class="meter-fill" style="width:${r.similarity_score}%"></div></div>
          </div>
          <div class="meter">
            <div class="meter-label">Skills</div>
            <div class="meter-track"><div class="meter-fill" style="width:${r.skill_score}%"></div></div>
          </div>
          <div class="meter">
            <div class="meter-label">Experience</div>
            <div class="meter-track"><div class="meter-fill" style="width:${r.experience_score}%"></div></div>
          </div>
          <div class="meter">
            <div class="meter-label">Education</div>
            <div class="meter-track"><div class="meter-fill" style="width:${r.education_score}%"></div></div>
          </div>
        </div>
        ${hybridBreakdown}
        <button class="expand-toggle">Show reasoning &amp; skills ▾</button>
        <div class="ticket-details">
          <p class="reasoning">${escapeHtml(r.reasoning)}</p>
          <div class="chips">${matchedChips}${missingChips}</div>
        </div>
      </div>
    `;

    const toggle = ticket.querySelector('.expand-toggle');
    const details = ticket.querySelector('.ticket-details');
    toggle.addEventListener('click', () => {
      const open = details.classList.toggle('open');
      toggle.textContent = open ? 'Hide reasoning & skills ▴' : 'Show reasoning & skills ▾';
    });

    ticketsEl.appendChild(ticket);
  });

  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
