"""Keep canonical HTML URLs and the public page sitemap consistent.

Adapted from ``QuantInvestStrats/docs/_ext/qis_indexing.py``:

    Copyright (c) Artur Sepp. That file is distributed under the MIT License; the permission
    notice of that licence is retained for the adapted portions. This file, as part of
    factorlasso, is distributed under the MIT License.

Each documentation channel keeps its own canonical URL: a development page or symbol may not
exist in the released build. The visible channel notice links roots rather than guessing that
an individual page is available in both versions.
"""

import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
EXCLUDED_PAGES = {"search", "genindex", "py-modindex"}


def canonical_baseurl(baseurl: str) -> str:
    """Return the build's own base URL with a trailing slash.

    Parameters
    ----------
    baseurl : str
        Configured ``html_baseurl``, with or without a trailing slash.

    Returns
    -------
    str
        Base URL with a trailing slash. Numbered release paths and deployments outside Read the
        Docs are returned unchanged apart from the slash.
    """
    parts = urlsplit(baseurl)
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path + "/", parts.query, parts.fragment))


def canonical_url(app: Any, pagename: str) -> str:
    """Return the same preferred URL for HTML metadata and sitemap entries.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Application with an HTML builder and a configured ``html_baseurl``.
    pagename : str
        Sphinx document name, without the output suffix.

    Returns
    -------
    str
        Absolute URL, using the directory URL for the site's ``index.html``.
    """
    uri = app.builder.get_target_uri(pagename)
    if uri == "index.html":
        uri = ""
    return urljoin(canonical_baseurl(app.config.html_baseurl), quote(uri, safe="/%"))


def set_canonical_url(
    app: Any, pagename: str, templatename: str, context: dict, doctree: Any
) -> None:
    """Set the canonical URL consumed by the HTML theme, including the landing page.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Running application.
    pagename : str
        Current document name.
    templatename : str
        HTML template selected by Sphinx; unchanged.
    context : dict
        Template variables; ``pageurl`` holds the canonical URL.
    doctree : docutils.nodes.document or None
        Parsed document, or None for generated helper pages; unused.
    """
    if app.builder.name == "html" and app.config.html_baseurl:
        context["pageurl"] = canonical_url(app, pagename)


def write_sitemap(app: Any, exception: Optional[Exception]) -> None:
    """Write a deterministic sitemap only after a successful HTML build.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Application with the complete discovered document inventory.
    exception : Exception or None
        Build failure, if any; a failed build must not publish a sitemap.
    """
    if exception is not None or app.builder.name != "html" or not app.config.html_baseurl:
        return
    namespace = SITEMAP_NAMESPACE
    root = ElementTree.Element(f"{{{namespace}}}urlset")
    pages = (
        name
        for name in app.env.found_docs
        if name not in EXCLUDED_PAGES and not name.startswith("_modules/")
    )
    for url in sorted({canonical_url(app, name) for name in pages}):
        entry = ElementTree.SubElement(root, f"{{{namespace}}}url")
        ElementTree.SubElement(entry, f"{{{namespace}}}loc").text = url
    ElementTree.indent(root)
    ElementTree.ElementTree(root).write(
        Path(app.outdir) / "sitemap.xml",
        encoding="utf-8",
        xml_declaration=True,
        default_namespace=namespace,
    )


PACKAGE = 'factorlasso'


def release_tag(release: str, baseurl: str) -> Optional[str]:
    """Pin links only for stable or matching versioned documentation builds."""
    channel = urlsplit(baseurl).path.rstrip("/").rsplit("/", 1)[-1]
    if channel in {"stable", release, f"v{release}"} and re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+", release
    ):
        return f"v{release}"
    return None


def link_homepage_release(app: Any, docname: str, source: list[str]) -> None:
    """Pin the homepage's portable Markdown links to the version being documented."""
    if docname != "index":
        return
    version = app.config.release
    tag = release_tag(version, app.config.html_baseurl)
    if not tag:
        return

    # Keep main, stable and releases/latest usable when reading index.md on GitHub.
    repo = "https://github.com/ArturSepp/factorlasso"
    docs = "https://factorlasso.readthedocs.io/en"
    fragment = "whats-new-in-" + version.replace(".", "")
    replacements = {
        "[What's new](#whats-new)": f"[What's new in {version}](#{fragment})",
        "## What's new\n": f"## What's new in {version}\n",
        f"{repo}/blob/main/src/factorlasso/": f"{repo}/blob/{tag}/src/factorlasso/",
        f"{repo}/tree/main/examples": f"{repo}/tree/{tag}/examples",
        f"{repo}/releases/latest": f"{repo}/releases/tag/{tag}",
        f"[versioned documentation]({docs}/stable/)": f"[versioned documentation]({docs}/{tag}/)",
    }
    for original, replacement in replacements.items():
        source[0] = source[0].replace(original, replacement)


def public_api_names() -> list[str]:
    """Return verified exports from the same contract used by the API producer."""
    from importlib import import_module
    import json

    package = import_module(PACKAGE)
    if PACKAGE == 'optimalportfolios':
        inventory = json.loads(
            (Path(__file__).resolve().parents[2] / 'tools' / 'docs_inventory.json')
            .read_text(encoding='utf-8')
        )
        names = {name for group in inventory['symbols'].values() for name in group}
        names.update(inventory['external_symbols'])
    else:
        names = set(package.__all__)
    for name in names:
        if name.startswith('_') or not hasattr(package, name):
            raise ValueError(f'Invalid public API inventory entry: {PACKAGE}.{name}')
    return sorted(names)


def release_channel(baseurl: str) -> str:
    """Describe the configured build channel without inferring a PyPI version.

    Parameters
    ----------
    baseurl : object
        The build's own configured URL.
    """
    channel = urlsplit(baseurl).path.rstrip('/').rsplit('/', 1)[-1]
    if channel == 'latest':
        return 'Development documentation'
    if channel == 'stable':
        return 'Released documentation'
    return 'Version-specific documentation'


def set_release_navigation(app, pagename, templatename, context, doctree) -> None:
    """Show the build channel and link to channel roots and generated navigation.

    Parameters
    ----------
    app : object
        Running Sphinx application.
    pagename : object
        Current document name.
    templatename : object
        Current template; unchanged.
    context : object
        HTML template variables, including the rendered body.
    doctree : object
        Parsed document; unused.
    """
    from html import escape

    base = app.config.html_baseurl
    if app.builder.name != 'html' or not base or 'body' not in context:
        return
    base = canonical_baseurl(base)
    release = str(getattr(app.config, "release", "unspecified"))
    links = []
    if urlsplit(base).netloc == "factorlasso.readthedocs.io":
        channels = [("latest", "Latest"), ("stable", "Stable")]
        tag = release_tag(release, base)
        if tag:
            channels.append((tag, tag))
        for slug, label in channels:
            url = urljoin(base, f"../{slug}/")
            links.append(f'<a href="{escape(url, quote=True)}">{label}</a>')
    index = escape(urljoin(base, "llms.txt"), quote=True)
    links.append(f'<a href="{index}">Markdown index</a>')
    version = escape(release)
    channel = escape(release_channel(base))
    notice = (
        '<aside class="oss-release-navigation" aria-label="Documentation version">'
        f'<strong>{channel} · {version}</strong>'
        f'<span>{" · ".join(links)}</span></aside>'
    )
    context['body'] = notice + context['body']


def write_llms(app, exception) -> None:
    """Generate deterministic Markdown from discovered pages and verified API exports.

    Parameters
    ----------
    app : object
        Successful HTML application with the merged Sphinx environment.
    exception : object
        Build failure, if any; failed builds publish no index.
    """
    base = app.config.html_baseurl
    if (exception is not None or getattr(app, 'statuscode', 0)
            or app.builder.name != 'html' or not base):
        return
    base = base.rstrip('/') + '/'
    def page_url(name):
        uri = app.builder.get_target_uri(name)
        return urljoin(base, quote('' if uri == 'index.html' else uri, safe='/%'))

    pages = sorted(name for name in app.env.found_docs
                   if name not in {'search', 'genindex', 'py-modindex'}
                   and not name.startswith(('_', 'generated/', 'api/generated/')))
    titles = getattr(app.env, 'titles', {})
    lines = [f'# {PACKAGE} documentation', '', '> ' + release_channel(base) + '.', '',
             'Build version: ' + str(getattr(app.config, 'release', 'unspecified')) + '.', '',
             '## Canonical documentation', '']
    for name in pages:
        title = titles[name].astext() if name in titles else name
        title = title.replace('[', '').replace(']', '').replace('\n', ' ')
        lines.append(f'- [{title}]({page_url(name)})')
    lines += ['', f'- [Public API exports]({urljoin(base, "llms-api.txt")})', '']
    names = public_api_names()
    objects = {entry[0]: entry for entry in app.env.get_domain('py').get_objects()}
    api = [f'# {PACKAGE} public API exports', '', '> ' + release_channel(base) + '.', '',
           'Generated from the API producer contract; links use actual Sphinx targets.', '']
    for name in names:
        full = f'{PACKAGE}.{name}'
        entry = objects.get(full)
        if entry is not None:
            _, _, _, docname, anchor, _ = entry
            url = page_url(docname) + ('#' + quote(anchor, safe='.-_') if anchor else '')
            api.append(f'- [{full}]({url})')
        else:
            # Some exported constants have no object directive. Do not invent an anchor.
            api.append(f'- `{full}` (exported; no individual Sphinx target)')
    out = Path(app.outdir)
    (out / 'llms.txt').write_text('\n'.join(lines), encoding='utf-8')
    (out / 'llms-api.txt').write_text('\n'.join(api) + '\n', encoding='utf-8')


def setup(app: Any) -> dict:
    """Register the page-metadata and end-of-build sitemap callbacks.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Application being configured.

    Returns
    -------
    dict
        Extension metadata; sitemap generation uses the complete merged inventory.
    """
    app.connect("source-read", link_homepage_release)
    app.connect("html-page-context", set_canonical_url)
    app.connect("build-finished", write_sitemap)
    app.connect('html-page-context', set_release_navigation)
    app.connect('build-finished', write_llms)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
