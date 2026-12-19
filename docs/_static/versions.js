// Read the Docs Custom Script for the immutable 1.4.0 build only. Newer
// builds render their own navigation in Sphinx and need no changes here.
(() => {
  const channel = location.pathname.split("/")[2];
  if (channel !== "stable" && channel !== "v1.4.0") return;
  const notice = document.querySelector(".oss-release-navigation");
  const oldLink = notice?.querySelector('a[href$="/v1.0.4/docs/index.md"]');
  if (!oldLink || !notice.textContent.includes("Build version: 1.4.0.")) return;

  function link(label, href) {
    const a = document.createElement("a");
    a.textContent = label;
    a.href = href;
    return a;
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
