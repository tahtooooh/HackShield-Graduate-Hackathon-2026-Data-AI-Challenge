import React, { useEffect, useState } from 'react';
import { ChevronRight, Lock, RefreshCw } from 'lucide-react';
import { reviewerApi } from './api.js';
import { Assessment } from './Assessment.jsx';
import { SiteLayout } from './SiteLayout.jsx';

const views = {
  pending: 'Awaiting review',
  reviewed: 'Reviewed',
  automatic: 'Automatic',
};

const routes = {
  human_review: 'Human review',
  fraud_review: 'Fraud review',
  automatic: 'Automatic',
};

const displayDate = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' });

function ReviewerLogin({ onSignIn }) {
  const [key, setKey] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function signIn(event) {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      await reviewerApi.signIn(key.trim());
      onSignIn();
    } catch (failure) {
      setError(failure.message);
      setBusy(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="sign-in-title">
      <div className="panel-heading"><h2 id="sign-in-title">Reviewer sign-in</h2></div>
      <form className="panel-body" onSubmit={signIn}>
        <p className="field-help">For the local demo, open <code>runs/reviewer-key.txt</code> in the project folder.</p>
        <div className="form-grid tracking-form">
          <label>Reviewer access key<input type="password" autoComplete="current-password" required
            value={key} onChange={(event) => setKey(event.target.value)} disabled={busy} /></label>
          <button type="submit" className="primary-button" disabled={busy}>
            <Lock size={15} aria-hidden="true" /> {busy ? 'Signing in…' : 'Sign in'}
          </button>
        </div>
        {error && <p className="inline-error" role="alert">{error}</p>}
      </form>
    </section>
  );
}

function ReviewDecision({ record, onSaved }) {
  const [outcome, setOutcome] = useState('');
  const [reviewer, setReviewer] = useState('');
  const [reason, setReason] = useState('');
  const [citations, setCitations] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const claimEvidence = record.assessment.evidence_store.evidences.filter((entry) =>
    !['fraud_benchmark', 'fraud_benchmark_error', 'photo_fraud_check'].includes(entry.attributes.kind),
  );

  async function save(event) {
    event.preventDefault();
    setError('');
    if (!citations.length) {
      setError('Select at least one item of supporting evidence.');
      return;
    }
    setBusy(true);
    try {
      const response = await reviewerApi.decide(record.receipt, { outcome, reviewer, reason, citations });
      onSaved(response.review);
    } catch (failure) {
      setError(failure.message);
      setBusy(false);
    }
  }

  if (record.route === 'automatic') return null;
  if (record.review) {
    const review = record.review;
    return (
      <section className="panel" aria-labelledby="human-decision-title">
        <div className="panel-heading"><h2 id="human-decision-title">Human decision</h2></div>
        <div className="panel-body human-result">
          <p className={`outcome ${review.outcome}`}>{review.outcome === 'covered' ? 'Covered' : 'Not covered'}</p>
          <p>{review.reason}</p>
          <p className="field-help">{review.reviewer} · {displayDate.format(new Date(review.decided_at))}</p>
          <p className="field-help">Evidence {review.citations.join(', ')}</p>
        </div>
      </section>
    );
  }

  return (
    <section className="panel" aria-labelledby="human-decision-title">
      <div className="panel-heading"><h2 id="human-decision-title">Make a decision</h2></div>
      <form onSubmit={save}>
        <fieldset className="panel-body decision-fields" disabled={busy}>
          <div className="form-grid">
            <div className="form-field">
              <label htmlFor="review-outcome">Coverage decision</label>
              <select id="review-outcome" required value={outcome} onChange={(event) => setOutcome(event.target.value)}>
                <option value="">Choose an outcome</option>
                <option value="covered">Covered</option>
                <option value="not_covered">Not covered</option>
              </select>
            </div>
            <label>Reviewer name or initials<input required maxLength={80} value={reviewer}
              onChange={(event) => setReviewer(event.target.value)} /></label>
            <label className="full-width">Reason shown to the claimant<textarea required maxLength={1200} rows={3}
              value={reason} onChange={(event) => setReason(event.target.value)} /></label>
          </div>
          <details className="evidence evidence-picker" open>
            <summary>Supporting evidence ({citations.length} selected)</summary>
            <ul>
              {claimEvidence.map((entry) => (
                <li key={entry.evidence_id}>
                  <label>
                    <input type="checkbox" checked={citations.includes(entry.evidence_id)}
                      onChange={(event) => setCitations((selected) => event.target.checked
                        ? [...selected, entry.evidence_id] : selected.filter((id) => id !== entry.evidence_id))} />
                    <span><strong>{entry.evidence_id}</strong><br />{entry.claim}</span>
                  </label>
                </li>
              ))}
            </ul>
          </details>
          {error && <p className="inline-error" role="alert">{error}</p>}
        </fieldset>
        <div className="form-actions">
          <button className="primary-button" type="submit" disabled={busy}>{busy ? 'Saving…' : 'Save final decision'}</button>
        </div>
      </form>
    </section>
  );
}

function ReviewQueue({ signOut }) {
  const [view, setView] = useState('pending');
  const [rows, setRows] = useState(null);
  const [selected, setSelected] = useState('');
  const [record, setRecord] = useState(null);
  const [queueError, setQueueError] = useState('');
  const [detailError, setDetailError] = useState('');
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let active = true;
    setQueueError('');
    setRows(null);
    reviewerApi.queue(view).then((data) => {
      if (active) setRows(data.claims);
    }).catch((error) => { if (active) setQueueError(error.message); });
    return () => { active = false; };
  }, [view, refresh]);

  useEffect(() => {
    if (!selected) return undefined;
    let active = true;
    setDetailError('');
    reviewerApi.detail(selected).then((data) => {
      if (active) setRecord(data);
    }).catch((error) => { if (active) setDetailError(error.message); });
    return () => { active = false; };
  }, [selected]);

  function selectView(next) {
    setView(next);
    setSelected('');
    setRecord(null);
    setDetailError('');
  }

  return (
    <main className="shell main-layout agent-layout" id="main">
      <section className="panel" aria-labelledby="queue-title">
        <div className="panel-heading form-heading">
          <h2 id="queue-title">Claim queue</h2>
          <button type="button" className="icon-button" aria-label="Refresh queue"
            onClick={() => setRefresh((count) => count + 1)}><RefreshCw size={16} aria-hidden="true" /></button>
        </div>
        <div className="queue-tabs" aria-label="Queue views">
          {Object.entries(views).map(([key, label]) => (
            <button key={key} type="button" aria-pressed={view === key} onClick={() => selectView(key)}>{label}</button>
          ))}
        </div>
        {queueError && <p className="alert" role="alert">{queueError}</p>}
        {!queueError && !rows && <p className="panel-body" role="status">Loading claims…</p>}
        {rows?.length === 0 && <p className="panel-body">There are no claims in this view.</p>}
        {rows?.length > 0 && (
          <ul className="case-list">
            {rows.map((claim) => (
              <li key={claim.receipt}>
                <button type="button" className="case-button" aria-pressed={selected === claim.receipt}
                  onClick={() => { if (selected !== claim.receipt) { setRecord(null); setSelected(claim.receipt); } }}>
                  <span className="case-text">
                    <span className="case-title">{claim.reference} <small className="queue-receipt">{claim.receipt.slice(0, 8)}</small></span>
                    <span className="case-id">{routes[claim.route]} · {displayDate.format(new Date(claim.submitted_at))}</span>
                  </span>
                  <ChevronRight size={16} aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="form-actions"><button type="button" className="text-button" onClick={signOut}>Sign out</button></div>
      </section>
      <div className="review-column">
        {detailError && <p className="alert" role="alert">{detailError}</p>}
        {!record && !detailError && <p className="panel panel-body">{selected ? 'Loading assessment…' : 'Select a claim to inspect its assessment.'}</p>}
        {record && (
          <>
            <Assessment result={record.assessment} review={record.review}
              photoSrc={record.photo_type ? `/api/reviewer/claims/${record.receipt}/photo` : ''} />
            <ReviewDecision key={record.receipt} record={record} onSaved={(review) => {
              setRecord({ ...record, review });
              setRefresh((count) => count + 1);
            }} />
          </>
        )}
      </div>
    </main>
  );
}

export function Reviewer() {
  const [signedIn, setSignedIn] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    reviewerApi.session().then((data) => setSignedIn(data.signed_in)).catch((failure) => setError(failure.message));
  }, []);

  async function signOut() {
    try {
      await reviewerApi.signOut();
      setSignedIn(false);
    } catch (failure) {
      setError(failure.message);
    }
  }

  return (
    <SiteLayout active="/agent" title="Reviewer workspace"
      summary="Review referred claims, inspect the evidence and record a final coverage decision.">
      {error && <p className="shell inline-error" role="alert">{error}</p>}
      {signedIn ? <ReviewQueue signOut={signOut} /> : (
        <main className="shell main-layout single-column" id="main">
          {signedIn === false && <ReviewerLogin onSignIn={() => setSignedIn(true)} />}
          {signedIn === null && !error && <p role="status">Opening reviewer workspace…</p>}
        </main>
      )}
    </SiteLayout>
  );
}
