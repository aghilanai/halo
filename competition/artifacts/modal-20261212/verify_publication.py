"""Verify final GitHub and HF Space publication with anonymous, read-only HTTP.

Run only after publication, in the Halo image. No token discovery, cookies,
credential helpers, uploads, retries or repository changes are performed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request

import yaml


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_hosted_html(published, deployed, space):
    """Allow only the observed HF static-host metadata insertions in the head."""
    if deployed == published:
        return True, {"mode": "byte-identical"}
    if not isinstance(deployed, bytes) or not isinstance(published, bytes):
        return False, {"mode": "missing-content"}
    script = re.search(
        rb'<head>(<script>window\.huggingface=\{variables:\{"SPACE_CREATOR_USER_ID":"[0-9a-f]{24}"\}\};</script>)',
        deployed,
    )
    title = re.search(rb'<title>([^<]+)</title>', published)
    if script is None or title is None or published.count(b'<head>') != 1 or published.count(b'</head>') != 1:
        return False, {"mode": "unrecognized-host-transformation"}
    title_attribute = html.escape(html.unescape(title.group(1).decode()), quote=True)
    thumbnail = f"https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/{space}.png"
    metadata = (
        f'<meta property="og:title" content="{title_attribute}">'
        f'<meta property="og:image" content="{thumbnail}">'
        '<meta name="twitter:card" content="summary_large_image">'
        f'<meta name="twitter:image" content="{thumbnail}">'
    ).encode()
    expected = published.replace(b'<head>', b'<head>' + script.group(1), 1)
    expected = expected.replace(b'</head>', metadata + b'</head>', 1)
    return deployed == expected, {
        "mode": "exact-content-plus-HF-static-head-metadata",
        "published_sha256": sha(published),
        "deployed_sha256": sha(deployed),
        "inserted_script_sha256": sha(script.group(1)),
        "inserted_social_metadata_sha256": sha(metadata),
        "scope": "Only the fixed creator-ID assignment and four exact social metadata tags; all other bytes must match.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repository", required=True, help="Public GitHub owner/repository")
    parser.add_argument("--branch", help="Optionally verify the named public branch points to --commit")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--writeup", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True, help="Passing validate_final.py JSON for this commit")
    parser.add_argument("--space", required=True, help="HF owner/Space or https://huggingface.co/spaces/owner/Space")
    parser.add_argument("--hosted-url", help="Explicit https://...hf.space origin; default follows public Space metadata")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("--commit must be a full lowercase SHA")
    slug_pattern = r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
    if not re.fullmatch(slug_pattern, args.repository):
        parser.error("--repository must be owner/repository")
    space = args.space.removeprefix("https://huggingface.co/spaces/").rstrip("/")
    if not re.fullmatch(slug_pattern, space):
        parser.error("--space must identify one HF Space")
    hosted = (args.hosted_url or f"https://{space.replace('/', '-').lower()}.hf.space").rstrip("/")
    parsed = urllib.parse.urlsplit(hosted)
    if parsed.scheme != "https" or not parsed.hostname.endswith(".hf.space") or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        parser.error("--hosted-url must be an HTTPS hf.space origin without credentials or a path")
    if args.output.exists():
        parser.error("Choose a new output path; publication receipts are immutable")
    if args.output.resolve().is_relative_to(args.manifest.resolve().parent.parent):
        parser.error("Receipt output must be outside the submission checkout")

    checks, detail, requests = {}, {}, []
    started = datetime.now(timezone.utc).isoformat()
    # urllib has no cookie jar or implicit Hugging Face/GitHub credential loading.
    opener = urllib.request.build_opener()

    def check(name, value, information=None):
        checks[name] = bool(value)
        if information is not None:
            detail[name] = information

    def fetch(name, url):
        record = {"name": name, "url": url, "at_utc": datetime.now(timezone.utc).isoformat()}
        requests.append(record)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Halo-Publication-Verifier/1.0", "Cache-Control": "no-cache", "Accept": "*/*"})
            with opener.open(request, timeout=30) as response:
                data = response.read(10_000_001)
                record.update(status=response.status, final_url=response.url, bytes=len(data), sha256=sha(data))
                check("http/" + name, response.status == 200 and len(data) <= 10_000_000)
                if response.status != 200 or len(data) > 10_000_000:
                    return None
                return data
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            record["error"] = f"{type(error).__name__}: {error}"
            check("http/" + name, False)
            return None

    def decode_json(name, data):
        try:
            value = json.loads(data) if data is not None else None
            check("json/" + name, isinstance(value, dict))
            return value if isinstance(value, dict) else {}
        except (ValueError, UnicodeError) as error:
            check("json/" + name, False, str(error))
            return {}

    try:
        local_manifest = args.manifest.read_bytes()
        local_writeup = args.writeup.read_bytes()
        validation_bytes = args.validation.read_bytes()
        validation = json.loads(validation_bytes)
        check("local_final_validation", validation.get("passed") is True and bool(validation.get("checks")) and all(value is True for value in validation["checks"].values()) and not validation.get("failed"))
        check("validated_commit", validation.get("details", {}).get("publication_head") == args.commit)
        manifest = yaml.safe_load(local_manifest)
        check("final_review", manifest["final_review"] is True)
        check("track", manifest["track"] == "opt-gpt-oss")
        check("modal_entry", "modal" in manifest["partner_tracks"] and bool(manifest["partner"]["used"]))
        check("space_manifest_binding", manifest["writeup"].rstrip("/") == f"https://huggingface.co/spaces/{space}")
        check("writeup_complete", not re.search(rb"\{\{[^}]+\}\}|> DRAFT", local_writeup))
        detail["expected"] = {"source_commit": args.commit, "repository": args.repository, "space": space, "hosted_url": hosted, "manifest_sha256": sha(local_manifest), "writeup_sha256": sha(local_writeup), "validation_sha256": sha(validation_bytes), "verifier_sha256": sha(Path(__file__).read_bytes())}
        # Fail before making network requests if local final gates have not passed.
        if not all(checks.values()):
            raise ValueError("Local final-validation prerequisites failed")
        github = f"https://raw.githubusercontent.com/{args.repository}/{args.commit}/competition/"
        remote_manifest = fetch("github_manifest", github + "submission.yaml")
        remote_writeup = fetch("github_writeup", github + "WRITEUP.md")
        check("github_manifest_exact", remote_manifest == local_manifest)
        check("github_writeup_exact", remote_writeup == local_writeup)
        if args.branch:
            encoded_branch = urllib.parse.quote(args.branch, safe="")
            branch = decode_json("github_branch", fetch("github_branch", f"https://api.github.com/repos/{args.repository}/commits/{encoded_branch}"))
            check("github_branch_commit", branch.get("sha") == args.commit)
        metadata = decode_json("space_metadata", fetch("space_metadata", f"https://huggingface.co/api/spaces/{space}"))
        if not args.hosted_url and isinstance(metadata.get("host"), str):
            published_host = metadata["host"].rstrip("/")
            host_parts = urllib.parse.urlsplit(published_host)
            if host_parts.scheme == "https" and host_parts.hostname and host_parts.hostname.endswith(".hf.space") and not any((host_parts.username, host_parts.password, host_parts.path, host_parts.query, host_parts.fragment)):
                hosted = published_host
                detail["expected"]["hosted_url"] = hosted
        check("space_host_binding", metadata.get("host", "").rstrip("/") == hosted)
        check("space_public", metadata.get("private") is False)
        check("space_id", metadata.get("id") == space)
        check("space_static", metadata.get("sdk") == "static")
        space_commit = metadata.get("sha", "")
        check("space_commit", bool(re.fullmatch(r"[0-9a-f]{40}", space_commit)))
        detail["space_commit"] = space_commit
        files = {}
        if checks["space_commit"]:
            prefix = f"https://huggingface.co/spaces/{space}/resolve/{space_commit}/"
            for filename in ("README.md", "index.html", "writeup.md", "build-provenance.json"):
                files[filename] = fetch("space_" + filename, prefix + filename)
        provenance = decode_json("space_provenance", files.get("build-provenance.json"))
        check("space_source_commit", provenance.get("source_ref") == args.commit and provenance.get("repository") == args.repository)
        check("space_source_sha256", provenance.get("source_sha256") == sha(local_writeup))
        check("space_not_draft", provenance.get("draft") is False)
        expected_names = {"README.md", "index.html", "writeup.md"}
        check("space_provenance_files", set(provenance.get("files", {})) == expected_names)
        for filename in expected_names:
            data = files.get(filename)
            check("space_hash/" + filename, data is not None and sha(data) == provenance.get("files", {}).get(filename))
        if files.get("README.md"):
            frontmatter = files["README.md"].decode().split("---", 2)
            card = yaml.safe_load(frontmatter[1]) if len(frontmatter) == 3 else {}
            check("space_card", card.get("sdk") == "static" and card.get("app_file") == "index.html")
        # The builder rewrites local Markdown links to the immutable GitHub commit.
        base = f"https://github.com/{args.repository}/blob/{args.commit}/competition/"
        def absolute_link(match):
            target = match.group(2)
            if urllib.parse.urlsplit(target).scheme or target.startswith("#"):
                return match.group(0)
            return f"[{match.group(1)}]({urllib.parse.urljoin(base, target)})"
        rendered_markdown = re.sub(r"\[([^\]]*)\]\(([^\s)]+)\)", absolute_link, local_writeup.decode()).encode()
        check("space_markdown_exact", files.get("writeup.md") == rendered_markdown)
        index = files.get("index.html") or b""
        check("space_index_source_link", (base + "WRITEUP.md").encode() in index)
        check("space_index_complete", bool(index) and b"{{" not in index and b"Draft for review" not in index)
        # Check the deployed version, not only the Hub's stored files.
        hosted_index = fetch("hosted_index", hosted + "/")
        hosted_writeup = fetch("hosted_writeup", hosted + "/writeup.md")
        hosted_provenance = fetch("hosted_provenance", hosted + "/build-provenance.json")
        content_matches, host_transform = verify_hosted_html(files.get("index.html"), hosted_index, space)
        check("hosted_index_content", hosted_index is not None and content_matches, host_transform)
        check("hosted_writeup_exact", hosted_writeup is not None and hosted_writeup == rendered_markdown)
        check("hosted_provenance_exact", hosted_provenance is not None and hosted_provenance == files.get("build-provenance.json"))
        # Detect publication changing while the immutable/version checks ran.
        final_metadata = decode_json("space_metadata_final", fetch("space_metadata_final", f"https://huggingface.co/api/spaces/{space}"))
        check("space_revision_stable", final_metadata.get("sha") == space_commit and final_metadata.get("private") is False)
    except Exception as error:
        check("verification_completed", False, f"{type(error).__name__}: {error}")
    receipt = {"passed": bool(checks) and all(checks.values()), "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "checks": checks, "failed": [name for name, passed in checks.items() if not passed], "details": detail, "requests": requests, "scope": "Anonymous read-only public GitHub commit and HF Space/raw/deployed-version checks. No publication mutation or credentials used."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": receipt["passed"], "checks": len(checks), "failed": receipt["failed"]}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
