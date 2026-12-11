async function getJson(url, options) {
  const response = await fetch(url, options);
  const json = response.headers.get('content-type')?.includes('application/json');
  const data = json ? await response.json() : null;
  if (!response.ok || !data) {
    throw new Error(data?.message || 'The local claim service could not complete the request.');
  }
  return data;
}

export function loadWorkspace() {
  return getJson('/api/workspace');
}

export function processClaim(form, sampleId, estimateMode, estimate, photo, fraudProfile = null) {
  const data = new FormData();
  data.set('claim', JSON.stringify(form));
  data.set('sample_id', sampleId);
  data.set('estimate_mode', estimateMode);
  if (estimateMode === 'upload' && estimate) data.set('estimate', estimate);
  if (photo) data.set('photo', photo);
  if (fraudProfile !== null) data.set('fraud_profile', JSON.stringify(fraudProfile));
  return getJson('/api/claims', { method: 'POST', body: data });
}

export function trackClaim(receipt) {
  return getJson(`/api/claims/${encodeURIComponent(receipt)}`);
}

function postJson(url, body) {
  return getJson(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
}

export const reviewerApi = {
  session: () => getJson('/api/reviewer/session'),
  signIn: (key) => postJson('/api/reviewer/session', { key }),
  signOut: () => getJson('/api/reviewer/session', { method: 'DELETE' }),
  queue: (view) => getJson(`/api/reviewer/claims?view=${view}`),
  detail: (receipt) => getJson(`/api/reviewer/claims/${receipt}`),
  decide: (receipt, review) => postJson(`/api/reviewer/claims/${receipt}/decision`, review),
};
