import React, { useEffect, useId, useRef, useState } from 'react';
import { ArrowRight, ChevronRight, FileText, Image, Plus, Upload } from 'lucide-react';
import { loadWorkspace, processClaim } from './api.js';
import { FraudProfile } from './FraudBenchmark.jsx';
import { SiteLayout } from './SiteLayout.jsx';

const sampleTitles = {
  'CLM-SYN-001': 'Covered collision',
  'CLM-SYN-002': 'Missing estimate',
  'CLM-SYN-003': 'Conflicting documents',
  'CLM-SYN-004': 'Mechanical failure',
};

const blankForm = {
  claim_id: '',
  policy_id: '',
  incident_type: 'collision',
  incident_date: '',
  estimated_amount_eur: '',
  description: '',
  reported_damage: '',
};

function sampleForm(sample) {
  return {
    claim_id: sample.claim_id,
    policy_id: sample.policy_id,
    incident_type: sample.incident.type,
    incident_date: sample.incident.date,
    estimated_amount_eur: sample.estimated_amount_eur,
    description: sample.incident.description,
    reported_damage: sample.incident.reported_damage || '',
  };
}

function SampleCases({ claims, current, onSelect, running }) {
  return (
    <section className="panel samples" id="sample-cases" aria-labelledby="sample-heading">
      <div className="panel-heading">
        <h2 id="sample-heading">Sample cases</h2>
        <p>Load a case to try a different outcome.</p>
      </div>
      <ul className="case-list">
        {claims.map((claim) => (
          <li key={claim.claim_id}>
            <button type="button" className="case-button" aria-pressed={current === claim.claim_id}
              disabled={running} onClick={() => onSelect(claim)}>
              <span className="case-text">
                <span className="case-title">{sampleTitles[claim.claim_id] || claim.claim_id}</span>
                <span className="case-id">{claim.claim_id}</span>
              </span>
              <ChevronRight size={16} aria-hidden="true" />
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function AttachmentField({ title, help, accept, filename, source, empty, Icon, disabled, onFile, onRemove, onRestore }) {
  const fileInput = useRef(null);
  const headingId = useId();
  const helpId = useId();
  return (
    <section className="attachments" aria-labelledby={headingId}>
      <div className="attachments-title">
        <div>
          <h3 id={headingId}>{title}</h3>
          <p id={helpId}>{help}</p>
        </div>
        <input ref={fileInput} type="file" accept={accept} hidden disabled={disabled}
          aria-labelledby={headingId} onChange={(event) => {
            onFile(event.target.files[0]);
            event.target.value = '';
          }} />
        <button className="secondary-button" type="button" aria-describedby={helpId} disabled={disabled}
          aria-label={`${filename ? 'Replace' : 'Choose'} ${title.toLowerCase()}`}
          onClick={() => fileInput.current.click()}>
          <Upload size={16} aria-hidden="true" />
          {filename ? 'Replace file' : 'Choose file'}
        </button>
      </div>
      {filename ? (
        <div className="document-row">
          <Icon size={20} aria-hidden="true" />
          <div><strong>{filename}</strong><small>{source}</small></div>
          <button type="button" className="text-button" aria-label={`Remove ${title.toLowerCase()}`} onClick={onRemove}>Remove</button>
        </div>
      ) : (
        <div className="document-row no-file">
          <span>{empty}</span>
          {onRestore && <button type="button" className="text-button" onClick={onRestore}>Restore sample</button>}
        </div>
      )}
    </section>
  );
}

export function App() {
  const [workspace, setWorkspace] = useState(null);
  const [loadError, setLoadError] = useState('');
  const [sample, setSample] = useState(null);
  const [form, setForm] = useState(blankForm);
  const [mode, setMode] = useState('none');
  const [file, setFile] = useState(null);
  const [photo, setPhoto] = useState(null);
  const [profile, setProfile] = useState(null);
  const [validationError, setValidationError] = useState('');
  const [running, setRunning] = useState(false);
  const formTarget = useRef(null);
  const estimate = sample?.documents.find((name) => /\.(pdf|txt)$/i.test(name));
  const policy = workspace?.policies.find((entry) => entry.policy_id === form.policy_id);

  function selectCase(selected, focus = true) {
    setSample(selected);
    setForm(selected ? sampleForm(selected) : blankForm);
    setMode(selected?.documents.some((name) => /\.(pdf|txt)$/i.test(name)) ? 'sample' : 'none');
    setFile(null);
    setPhoto(null);
    setProfile(null);
    setValidationError('');
    if (focus) formTarget.current?.focus();
  }

  function fetchWorkspace() {
    setLoadError('');
    loadWorkspace().then((data) => {
      setWorkspace(data);
    }).catch(() => {
      setLoadError('Could not reach the local claim service. Start the Python server and try again.');
    });
  }

  useEffect(fetchWorkspace, []);

  function updateField(event) {
    setForm((current) => ({ ...current, [event.target.name]: event.target.value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setRunning(true);
    setValidationError('');
    try {
      const output = await processClaim(form, sample?.claim_id || '', mode, file, photo, profile);
      window.location.assign(`/track#${output.receipt}`);
    } catch (error) {
      setValidationError(error.message || 'The assessment could not be completed.');
      setRunning(false);
    }
  }

  function changeEstimate(nextMode) {
    setMode(nextMode);
    setFile(null);
    setValidationError('');
  }

  function chooseAttachment(selected, allowed, errorMessage, apply) {
    if (!selected) return;
    if (!allowed.test(selected.name) || selected.size > 8_000_000) {
      setValidationError(errorMessage);
      return;
    }
    setValidationError('');
    apply(selected);
  }

  return (
    <SiteLayout active="/" title="Submit a motor claim"
      summary="Tell us what happened and attach any supporting documents or photos.">
      <main className="shell main-layout" id="main">
        <section className="panel claim-panel" aria-labelledby="claim-heading">
          <div className="panel-heading form-heading">
            <div>
              <h2 id="claim-heading" ref={formTarget} tabIndex={-1}>Claim details</h2>
              <p>Enter a synthetic claim or load one of the sample cases.</p>
            </div>
            <button type="button" className="secondary-button" disabled={running || !workspace}
              onClick={() => selectCase(null)}>
              <Plus size={17} aria-hidden="true" /> Reset form
            </button>
          </div>
          {loadError && (
            <div className="alert" role="alert">
              <p>{loadError}</p><button type="button" className="text-button" onClick={fetchWorkspace}>Try again</button>
            </div>
          )}
          {!workspace && !loadError && <p className="loading-form" role="status">Loading claim fixtures…</p>}
          {workspace && (
            <form onSubmit={handleSubmit}>
              <fieldset disabled={running} className="claim-fields">
                <div className="form-grid">
                  <label>Claim reference
                    <input name="claim_id" value={form.claim_id} onChange={updateField}
                      placeholder="CLM-DEMO-001" required maxLength={80} />
                  </label>
                  <div className="form-field">
                    <label htmlFor="policy">Policy</label>
                    <select id="policy" name="policy_id" value={form.policy_id} onChange={updateField} required>
                      <option value="">Select a policy</option>
                      {workspace.policies.map((entry) => (
                        <option key={entry.policy_id} value={entry.policy_id}>{entry.policy_id}</option>
                      ))}
                    </select>
                  </div>
                  <div className="form-field">
                    <label htmlFor="incident-type">Incident type</label>
                    <select id="incident-type" name="incident_type" value={form.incident_type} onChange={updateField}>
                      <option value="collision">Collision</option>
                      <option value="mechanical_failure">Mechanical failure</option>
                      <option value="other">Other / unclear</option>
                    </select>
                  </div>
                  <label>Incident date
                    <input name="incident_date" type="date" value={form.incident_date} onChange={updateField} required />
                  </label>
                  <label>Claimed amount
                    <span className="currency-input">
                      <span aria-hidden="true">€</span>
                      <input name="estimated_amount_eur" type="number" min="0" step="0.01" aria-label="Claimed amount in EUR"
                        value={form.estimated_amount_eur} onChange={updateField} required />
                    </span>
                  </label>
                  {policy && <p className="policy-note">Policy deductible <strong>€{policy.deductible_eur.toLocaleString('en-IE')}</strong></p>}
                  {workspace.photo_enabled && (
                    <div className="form-field full-width">
                      <label htmlFor="reported-damage">Main damage reported (optional)</label>
                      <select id="reported-damage" name="reported_damage" value={form.reported_damage} onChange={updateField}>
                        <option value="">Select a damage type</option>
                        {workspace.damage_types?.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                      </select>
                    </div>
                  )}
                  <label className="full-width">Incident description
                    <textarea name="description" value={form.description} onChange={updateField}
                      required maxLength={1200} rows={2} placeholder="Describe what happened and where the vehicle was damaged." />
                  </label>
                </div>
                <AttachmentField title="Repair estimate" help="Optional · PDF or TXT, up to 8 MB"
                  accept=".pdf,.txt" Icon={FileText} empty="No repair estimate attached."
                  filename={mode === 'sample' ? estimate : file?.name}
                  source={mode === 'sample' ? 'Supplied fixture' : 'Uploaded estimate'}
                  onFile={(selected) => chooseAttachment(selected, /\.(pdf|txt)$/i,
                    'Choose a PDF or TXT repair estimate up to 8 MB.', (accepted) => {
                      setFile(accepted);
                      setMode('upload');
                    })}
                  onRemove={() => changeEstimate('none')}
                  onRestore={estimate ? () => changeEstimate('sample') : undefined} />
                <AttachmentField title="Damage photo" accept=".jpg,.jpeg,.png" Icon={Image}
                  help={workspace.photo_enabled ? 'Optional · JPEG or PNG, up to 8 MB' : 'Photo analysis requires a local VehiDE checkpoint.'}
                  empty="No damage photo attached." disabled={!workspace.photo_enabled}
                  filename={photo?.name} source="Uploaded photo"
                  onFile={(selected) => chooseAttachment(selected, /\.(jpe?g|png)$/i,
                    'Choose a JPEG or PNG damage photo up to 8 MB.', setPhoto)}
                  onRemove={() => {
                    setPhoto(null);
                    setValidationError('');
                  }} />
                {workspace.fraud_model && <FraudProfile model={workspace.fraud_model}
                  profile={profile} onChange={setProfile} />}
              </fieldset>
              {validationError && <p className="alert submit-alert" role="alert">{validationError}</p>}
              <div className="form-actions">
                <button className="primary-button" type="submit" disabled={running}>
                  {running ? 'Submitting…' : 'Submit claim'} <ArrowRight size={18} aria-hidden="true" />
                </button>
              </div>
            </form>
          )}
        </section>
        <aside className="review-column" aria-label="Sample cases">
          <SampleCases claims={workspace?.claims || []} current={sample?.claim_id}
            onSelect={selectCase} running={running} />
        </aside>
      </main>
    </SiteLayout>
  );
}
