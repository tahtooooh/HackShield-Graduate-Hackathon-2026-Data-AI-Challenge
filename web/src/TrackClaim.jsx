import React, { useEffect, useRef, useState } from 'react';
import { trackClaim } from './api.js';
import { SiteLayout } from './SiteLayout.jsx';

const receiptPattern = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
const money = new Intl.NumberFormat('en-IE', { style: 'currency', currency: 'EUR' });

export function TrackClaim() {
  const [receipt, setReceipt] = useState(window.location.hash.slice(1));
  const [status, setStatus] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const requestNumber = useRef(0);

  async function check(trackingId) {
    const request = ++requestNumber.current;
    setError('');
    setStatus(null);
    const id = trackingId.trim().toLowerCase();
    if (!receiptPattern.test(id)) {
      setError('Enter the tracking ID you received after submission.');
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const nextStatus = await trackClaim(id);
      if (request === requestNumber.current) {
        setStatus(nextStatus);
        window.history.replaceState(null, '', `/track#${id}`);
      }
    } catch (failure) {
      if (request === requestNumber.current) setError(failure.message);
    } finally {
      if (request === requestNumber.current) setLoading(false);
    }
  }

  useEffect(() => {
    function loadFromLink() {
      const id = window.location.hash.slice(1);
      if (id === 'main') return;
      setReceipt(id);
      if (id) {
        check(id);
      } else {
        requestNumber.current += 1;
        setStatus(null);
        setError('');
        setLoading(false);
      }
    }
    loadFromLink();
    window.addEventListener('hashchange', loadFromLink);
    return () => window.removeEventListener('hashchange', loadFromLink);
  }, []);

  const outcome = status?.outcome === 'covered' ? 'Covered' : 'Not covered';
  return (
    <SiteLayout active="/track" title="Track a claim" summary="Use your tracking ID to see the latest decision.">
      <main className="shell main-layout single-column" id="main">
        <section className="panel" aria-labelledby="tracking-title">
          <div className="panel-heading"><h2 id="tracking-title">Claim status</h2></div>
          <form className="panel-body" onSubmit={(event) => { event.preventDefault(); check(receipt); }}>
            <div className="form-grid tracking-form">
              <label>Tracking ID<input name="receipt" value={receipt} maxLength={36} required
                onChange={(event) => setReceipt(event.target.value)} disabled={loading} /></label>
              <button className="primary-button" type="submit" disabled={loading}>
                {loading ? 'Checking…' : 'Check status'}
              </button>
            </div>
            {error && <p className="inline-error" role="alert">{error}</p>}
          </form>
          {status && (
            <div className="panel-body tracking-result" role="status">
              <p className="result-reference">Claim {status.reference}</p>
              {status.status === 'in_review' ? (
                <>
                  <p className="outcome review">In review</p>
                  <p>A reviewer will check your claim. Keep your tracking ID to check back here.</p>
                </>
              ) : (
                <>
                  <p className={`outcome ${status.outcome}`}>{outcome}</p>
                  <p>{status.explanation}</p>
                  {status.eligible_amount_eur != null && <p>Eligible payment {money.format(status.eligible_amount_eur)}</p>}
                </>
              )}
              <a className="text-button" href="/">Submit another claim</a>
            </div>
          )}
        </section>
      </main>
    </SiteLayout>
  );
}
