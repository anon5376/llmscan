// The only network code in the app: same-origin JSON calls to the llmscan process that served this page.

const KEY = 'llmscan-token';

function takeToken() {
  const fromHash = new URLSearchParams(location.hash.slice(1)).get('token');
  if (fromHash) {
    sessionStorage.setItem(KEY, fromHash);
    history.replaceState(null, '', location.pathname); // keep the secret out of the address bar and history
  }
  return sessionStorage.getItem(KEY);
}

export const token = takeToken();

export class ApiError extends Error {}

export async function api(path, body) {
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      method: body === undefined ? 'GET' : 'POST',
      headers: { 'X-LLMScan-Token': token ?? '', ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError('llmscan is no longer running. Start it again to continue.');
  }
  let data = null;
  try { data = await response.json(); } catch { /* reported below */ }
  if (!response.ok) throw new ApiError(data?.error ?? `The request failed (${response.status}).`);
  return data;
}
