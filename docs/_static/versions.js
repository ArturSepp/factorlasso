// Read the Docs loads this file from latest for all versions. Only patch the
// two archived builds with stale navigation. New builds use the Sphinx extension.
(() => {
  const channel = location.pathname.split("/")[2];
  const notice = document.querySelector(".oss-release-navigation");
  if (!notice) return;
  const version = notice.querySelector("strong")?.textContent.split(" · ").pop();
  const pinned = notice.querySelector('a[href$="/en/v1.4.0/"]');
  if (version === "1.4.1" && pinned && (channel === "stable" || channel === "v" + version)) {
    update141(pinned);
    return;
  }
  if (channel !== "stable" && channel !== "v1.4.0") return;
  const oldLink = notice.querySelector('a[href$="/v1.0.4/docs/index.md"]');
  if (!oldLink || !notice.textContent.includes("Build version: 1.4.0.")) return;

  function link(label, href) {
    const a = document.createElement("a");
    a.textContent = label;
    a.href = href;
    return a;
  }

  function replaceText(element, before, after) {
    for (const node of element.childNodes) {
      if (node.nodeType === Node.TEXT_NODE && node.data.includes(before)) {
        node.data = node.data.replace(before, after);
      }
    }
  }

  function update141(versionLink) {
    const tag = "v" + version;
    versionLink.href = "/en/" + tag + "/";
    versionLink.textContent = tag;

    // Only touch instructions for the current checkout. Dates and historical
    // minimum versions in articles and the compatibility table must stay intact.
    const page = location.pathname.split("/").pop();
    if (["task-guides.html", "conditional_pooled_signs_theory.html",
         "hierarchical_pooling.html", "production_bootstrap.html",
         "production_test_inversion.html"].includes(page)) {
      for (const p of document.querySelectorAll("article p")) {
        replaceText(p, "For 1.4.0,", "For " + version + ",");
        replaceText(p, "1.4.0 checkout", version + " checkout");
      }
    }

    const news = document.getElementById("what-s-new-in-1-4-0");
    if (!news) return;
    for (const a of document.querySelectorAll('article a[href*="/v1.4.0"]')) {
      a.href = a.href.replace("/v1.4.0", "/" + tag);
      if (a.textContent.includes("1.4.0")) a.textContent = version + " release notes";
    }
    replaceText(document.querySelector("#versions-and-compatibility p"), "1.4.0", version);
    const bookmark = document.createElement("span");
    bookmark.id = news.id;
    const alias = document.createElement("span");
    alias.id = "whats-new-in-" + version.replaceAll(".", "");
    news.prepend(bookmark, alias);
    news.id = "what-s-new-in-" + version.replaceAll(".", "-");
    for (const a of document.querySelectorAll('a[href="#what-s-new-in-1-4-0"]')) {
      a.href = "#" + news.id;
      if (!a.classList.contains("headerlink")) a.textContent = "What’s new in " + version;
    }
    const heading = news.querySelector("h2");
    heading.firstChild.textContent = "What’s new in " + version;
    const intro = document.createElement("p");
    intro.append("The ", link("PyPI README", "https://pypi.org/project/factorlasso/"),
      " now links directly to the model and prior guides. Its documentation link opens the stable site. ",
      "Example tables now fit narrow screens. Estimators and dependencies are unchanged.");
    const examples = document.createElement("h3");
    examples.textContent = "Explore the estimators";
    heading.after(intro, news.lastElementChild, examples);
    for (const p of news.querySelectorAll("p")) replaceText(p, "Eight new enums", "Eight enums");
    for (const strong of news.querySelectorAll("p strong")) {
      if (strong.textContent === "Four new worked examples") strong.textContent = "Four worked examples";
    }
  }

  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = "/en/latest/_static/navigation.css";
  document.head.append(css);

  const title = document.createElement("strong");
  title.textContent = channel === "stable" ? "Stable · 1.4.0" : "Version · 1.4.0";
  const links = document.createElement("span");
  links.append(link("Latest", "/en/latest/"), " · ", link("Stable", "/en/stable/"),
    " · ", link("v1.4.0", "/en/v1.4.0/"), " · ", link("Markdown index", "llms.txt"));
  notice.classList.remove("admonition", "note");
  notice.replaceChildren(title, links);

  const versions = document.querySelector("#versions-and-compatibility");
  const start = document.querySelector("#start-here");
  if (!versions || !start) return;
  versions.querySelector("p").replaceChildren(
    "This build documents FactorLasso 1.4.0. Use ",
    link("Stable", "/en/stable/"), " for the current release or ",
    link("Latest", "/en/latest/"), " for development documentation."
  );

  const shortcuts = document.createElement("ul");
  for (const [label, href] of [
    ["Getting started", "getting-started.html"],
    ["Choose a model", "https://github.com/ArturSepp/factorlasso/blob/v1.4.0/src/factorlasso/linear_model/README.md"],
    ["Choose a prior", "https://github.com/ArturSepp/factorlasso/blob/v1.4.0/src/factorlasso/priors/README.md"],
    ["Illustrative examples", "task-guides.html"],
    ["Analytics gallery", "analytics_gallery.html"],
    ["What’s new in 1.4.0", "https://github.com/ArturSepp/factorlasso/releases/tag/v1.4.0"],
  ]) {
    const item = document.createElement("li");
    item.append(link(label, href));
    shortcuts.append(item);
  }
  start.querySelector("h2").after(shortcuts);
  // Keep the original introduction and attribution in the page.
  const intro = versions.previousElementSibling;
  if (intro?.matches("p")) intro.before(start);
})();
