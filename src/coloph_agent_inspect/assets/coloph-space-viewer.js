// Follow Space CDN redirects for public Inspect logs.
// The public log can redirect to the Space's CDN. Keep Inspect's redirect
// restriction for other log URLs. The page's CSP limits the allowed CDN.
const publicLogs = new URL('./logs/', location.href)
const fetchLog = globalThis.fetch.bind(globalThis)

globalThis.fetch = (input, options) => {
  const request = input instanceof Request ? input : null
  const url = new URL(request?.url ?? input, location.href)
  const method = options?.method ?? request?.method ?? 'GET'
  const redirect = options?.redirect ?? request?.redirect
  if (
    redirect === 'error' &&
    ['GET', 'HEAD'].includes(method) &&
    url.origin === publicLogs.origin &&
    url.pathname.startsWith(publicLogs.pathname) &&
    /^(?:run|[0-9a-f]{64})\.(?:eval|json)$/.test(
      url.pathname.slice(publicLogs.pathname.length),
    )
  ) {
    return fetchLog(input, {
      ...options,
      redirect: 'follow',
      credentials: 'omit',
    })
  }
  return fetchLog(input, options)
}
