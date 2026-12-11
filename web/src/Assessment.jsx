import React, { useState } from 'react';
import { ChevronDown, Download } from 'lucide-react';
import { FraudModelResult } from './FraudBenchmark.jsx';

const routeLabels = {
  automatic: 'Automatic',
  human_review: 'Human review',
  fraud_review: 'Fraud review',
};

const decisions = {
  covered: 'Covered',
  not_covered: 'Not covered',
  undetermined: 'Undetermined',
};

const money = new Intl.NumberFormat('en-IE', { style: 'currency', currency: 'EUR' });

function downloadResult(result, review) {
  const data = review ? { ...result, human_review: review } : result;
  const href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
  );
  const link = document.createElement('a');
  link.href = href;
  link.download = `${result.decision.claim_id.replace(/[^a-z0-9_-]/gi, '_')}-decision.json`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function PhotoAnalysis({ photoSrc, evidence }) {
  const [showMask, setShowMask] = useState(true);
  const { findings, model, mask_png: mask } = evidence.attributes;
  const percent = new Intl.NumberFormat('en-IE', { style: 'percent', maximumSignificantDigits: 2 });

  return (
    <section className="photo-analysis" aria-labelledby="photo-analysis-heading">
      <h3 id="photo-analysis-heading">Photo analysis</h3>
      <p className="photo-model">{model} · Pilot model</p>
      <p className="field-help">Review these predictions against the photo. Small or overlapping damage can be missed.</p>
      {photoSrc && (
        <div className="photo-preview">
          <img className="claim-photo" src={photoSrc} alt="Uploaded vehicle" />
          {showMask && findings.length > 0 && (
            <img className="damage-mask" src={`data:image/png;base64,${mask}`} alt="" />
          )}
        </div>
      )}
      {findings.length > 0 ? (
        <>
          <label className="mask-control">
            <input type="checkbox" checked={showMask} onChange={(event) => setShowMask(event.target.checked)} />
            Show predicted areas
          </label>
          <dl className="photo-labels" aria-label="Predicted share of image pixels">
            {findings.map((item) => (
              <div key={item.class_id}>
                <dt><span className="color-swatch" style={{ backgroundColor: item.color }} aria-hidden="true" />{item.label}</dt>
                <dd>{percent.format(item.pixel_fraction)}</dd>
              </div>
            ))}
          </dl>
          <p className="photo-model">Percentages show the share of image pixels assigned each label.</p>
        </>
      ) : <p>No damage pixels flagged by the model.</p>}
    </section>
  );
}

const photoCheckStatuses = {
  unavailable: 'Insufficient inputs',
  inconclusive: 'Inconclusive',
  supports_report: 'Reported damage appears in prediction',
  possible_mismatch: 'Possible discrepancy',
};

function PhotoFraudCheck({ evidence, route }) {
  const { status, reported_label: reported, historical_flag: flagged, requires_review: needsReview } = evidence.attributes;
  const combinedResult = needsReview
    ? (route === 'human_review' ? 'Human verification requested' : 'Photo needs verification')
    : 'No additional referral';
  return (
    <section className="photo-analysis" aria-labelledby="photo-fraud-heading">
      <h3 id="photo-fraud-heading">Photo and fraud cross-check</h3>
      <dl className="summary">
        {reported && <div><dt>Reported damage</dt><dd>{reported}</dd></div>}
        <div><dt>Photo comparison</dt><dd>{photoCheckStatuses[status]}</dd></div>
        <div><dt>Historical fraud model</dt><dd>{flagged == null ? 'Unavailable' : flagged ? 'At or above threshold' : 'Below threshold'}</dd></div>
        <div><dt>Combined result</dt><dd>{combinedResult}</dd></div>
      </dl>
      <p className="field-help">{evidence.claim}</p>
    </section>
  );
}

export function Assessment({ result, photoSrc, review }) {
  const { decision, evidence_store: evidenceStore } = result;
  const photoEvidence = evidenceStore.evidences.find((item) =>
    item.attributes.kind === 'damage_prediction',
  );
  const fraudEvidence = evidenceStore.evidences.find((item) =>
    ['fraud_benchmark', 'fraud_benchmark_error'].includes(item.attributes.kind),
  );
  const photoFraudEvidence = evidenceStore.evidences.find((item) => item.attributes.kind === 'photo_fraud_check');
  const evidence = evidenceStore.evidences.filter((item) =>
    decision.citations.includes(item.evidence_id),
  );
  const hasSignals = decision.fraud_signals.length > 0;
  const routeTone = decision.route === 'automatic' ? decision.decision : 'review';
  const errors = evidenceStore.processing_errors;

  return (
    <section className="panel assessment" aria-labelledby="result-heading">
      <div className="panel-heading result-heading">
        <div>
          <h2 id="result-heading">Pipeline assessment</h2>
          <p className="result-reference">{decision.claim_id}</p>
        </div>
        <button className="icon-button" type="button" aria-label="Download decision JSON"
          title="Download decision JSON" onClick={() => downloadResult(result, review)}>
          <Download size={17} aria-hidden="true" />
        </button>
      </div>
        <div className="assessment-body">
          <p className={`outcome ${routeTone}`}>{decisions[decision.decision]}</p>
          <p className="reason">{decision.explanation}</p>
          <dl className="summary">
            <div><dt>Review route</dt><dd>{routeLabels[decision.route]}</dd></div>
            <div><dt>Rule-based fraud risk</dt><dd>{decision.fraud_risk === 'unknown'
              ? `Unknown · ${decision.fraud_score.toFixed(2)}`
              : `${decision.fraud_score.toFixed(2)} / 1.00`}</dd></div>
            {decision.eligible_amount_eur != null &&
              <div><dt>Eligible payment</dt><dd>{money.format(decision.eligible_amount_eur)}</dd></div>}
            <div><dt>Policy clauses</dt><dd>{decision.clause_citations.join(', ') || 'None'}</dd></div>
            <div><dt>Evidence confidence</dt><dd>{decision.needs_human_review ? 'Awaiting review' : `${decision.confidence.toFixed(2)} / 1.00`}</dd></div>
            <div><dt>Pipeline time</dt><dd>{result.processing_time_ms.toFixed(1)} ms</dd></div>
          </dl>
          {photoFraudEvidence && <PhotoFraudCheck evidence={photoFraudEvidence} route={decision.route} />}
          {photoEvidence && <PhotoAnalysis key={photoSrc} photoSrc={photoSrc} evidence={photoEvidence} />}
          {fraudEvidence && <FraudModelResult evidence={fraudEvidence} />}
          {hasSignals && (
            <div className="findings">
              <h3>Fraud signals</h3>
              <ul>{decision.fraud_signals.map((signal) => (
                <li key={signal.evidence_ids.join(':') + signal.code}>
                  {signal.explanation} <strong>+{signal.contribution.toFixed(2)}</strong>
                </li>
              ))}</ul>
            </div>
          )}
          {errors?.length > 0 && (
            <div className="findings">
              <h3>Processing issues</h3>
              <ul>{errors.map((error) => <li key={error.evidence_ids[0]}>{error.message}</li>)}</ul>
            </div>
          )}
          <details className="evidence">
            <summary>View cited evidence ({evidence.length}) <ChevronDown size={16} aria-hidden="true" /></summary>
            <ul>{evidence.map((entry) => (
              <li key={entry.evidence_id}>
                <strong>{entry.attributes.clause_id || entry.evidence_id}</strong>
                <span>{entry.claim}</span>
                <small>{entry.source_ref}</small>
              </li>
            ))}</ul>
          </details>
          <details className="evidence">
            <summary>Processing trace <ChevronDown size={16} aria-hidden="true" /></summary>
            <ul>{result.trace.map((item) => (
              <li key={item.stage}><strong>{item.stage.replaceAll('_', ' ')}</strong>
                <span>{item.status}{item.elapsed_ms != null ? ` · ${item.elapsed_ms.toFixed(1)} ms` : ''}</span>
              </li>
            ))}</ul>
          </details>
        </div>
    </section>
  );
}
