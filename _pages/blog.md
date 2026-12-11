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
    </li>
  {% endfor %}
</ul>
