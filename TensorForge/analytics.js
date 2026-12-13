---
layout: null
sitemap: false
---
{% assign token = site.analytics.cloudflare_token | default: "" | strip %}
{% if jekyll.environment == "production" and site.analytics.provider == "cloudflare" and token != "" %}
// The explorer's standalone pages do not use the Jekyll layout.
const beacon = document.createElement('script');
beacon.type = 'module';
beacon.src = 'https://static.cloudflareinsights.com/beacon.min.js';
beacon.dataset.cfBeacon = JSON.stringify({ token: {{ token | jsonify }}, spa: false });
document.body.append(beacon);
{% endif %}
