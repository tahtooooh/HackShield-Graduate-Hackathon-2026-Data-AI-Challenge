import React from 'react';

export function FraudProfile({ model, profile, onChange }) {
  return (
    <section className="attachments" aria-labelledby="fraud-profile-title">
      <div className="attachments-title">
        <div>
          <h3 id="fraud-profile-title">Fraud model test</h3>
          <p>Optional · Give the historical model a separate test profile.</p>
        </div>
      </div>
      <label className="mask-control">
        <input type="checkbox" checked={profile !== null}
          onChange={(event) => onChange(event.target.checked ? { ...model.example } : null)} />
        Run the fraud model
      </label>
      {profile !== null && (
        <details className="evidence fraud-profile-fields">
          <summary>Edit the synthetic test profile</summary>
          <div className="form-grid">
            {model.fields.map((field) => (
              <div className="form-field" key={field.name}>
                <label htmlFor={`benchmark-${field.name}`}>{field.label}</label>
                <select id={`benchmark-${field.name}`} value={profile[field.name]}
                  onChange={(event) => onChange({ ...profile, [field.name]: event.target.value })}>
                  {field.options.map((value) => <option key={value} value={value}>{value === '0' ? 'Not recorded' : value}</option>)}
                </select>
              </div>
            ))}
          </div>
        </details>
      )}
    </section>
  );
}

export function FraudModelResult({ evidence }) {
  const { model, score, threshold, flagged, profile, kind, training_rows: trainingRows } = evidence.attributes;

  return (
    <section className="photo-analysis" aria-labelledby="fraud-result-title">
      <h3 id="fraud-result-title">Historical fraud model</h3>
      {kind === 'fraud_benchmark_error' ? (
        <p className="inline-error">{evidence.claim}</p>
      ) : (
        <>
          <p className="field-help">{model} · {trainingRows ? `Trained on ${trainingRows.toLocaleString('en-IE')} profiles` : 'Advisory benchmark'}</p>
          <dl className="summary">
            <div><dt>Model score</dt><dd>{score.toFixed(4)} / 1.00</dd></div>
            <div><dt>Historical threshold</dt><dd>{threshold.toFixed(4)}</dd></div>
            <div><dt>Benchmark result</dt><dd>{flagged ? 'At or above threshold' : 'Below threshold'}</dd></div>
          </dl>
          <p className="field-help">This score can support a human review when the photo check also finds a discrepancy.</p>
          <details className="evidence">
            <summary>View model inputs</summary>
            <dl className="summary">
              {Object.entries(profile).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
            </dl>
          </details>
        </>
      )}
    </section>
  );
}
