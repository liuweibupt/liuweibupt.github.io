---
layout: archive
title: "Blog"
permalink: /blog/
author_profile: true
---

{% assign articles = site.pages | where: "type", "blog" | sort: "title" %}
<ul class="lw-entry-list" role="list">
  {% for article in articles %}
    <li>
      <h2><a href="{{ article.url | relative_url }}">{{ article.title | escape }}</a></h2>
      <p>{{ article.excerpt | escape }}</p>
      {% if article.alternate %}
        <p><a href="{{ article.alternate.url | relative_url }}" lang="{{ article.alternate.lang }}" hreflang="{{ article.alternate.lang }}">{{ article.alternate.label | escape }}</a></p>
      {% endif %}
    </li>
  {% endfor %}
</ul>
