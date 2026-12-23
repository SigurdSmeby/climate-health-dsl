"""``dsl run --watch``: run again on every save, and reload the open plot."""
import functools
import http.server
import threading
import time
import webbrowser
from pathlib import Path

from dsl.cli.run import _run_once


def _changed(path: str, last_mtime: float) -> tuple[bool, float]:
    """Has ``path``'s mtime moved since ``last_mtime``?

    A missing file (mid-save by some editors) counts as unchanged.

    Args:
        path: File to check.
        last_mtime: The mtime last observed.

    Returns:
        (changed, mtime): whether it changed, and the current mtime to
        remember for the next check (unchanged from last_mtime if missing).
    """
    try:
        # Nanoseconds, and != rather than >: an editor that writes twice
        # within one clock tick, or restores an older copy, still counts as
        # a change — and a save the watcher misses is a save the author
        # waits for forever.
        mtime = Path(path).stat().st_mtime_ns
    except FileNotFoundError:
        return False, last_mtime
    return mtime != last_mtime, mtime


# Injected into plot.html under --watch: poll a version the server bumps on each
# re-run and reload only when it actually changes (so the page doesn't flicker
# or reset zoom/pan between edits).
_RELOAD_SCRIPT = """
<script>
(function () {
  let last = null;
  setInterval(async function () {
    try {
      const v = await (await fetch("/__plot_version__", {cache: "no-store"})).text();
      if (last !== null && v !== last) location.reload();
      last = v;
    } catch (e) { /* server gone (watch stopped): stop trying */ }
  }, 700);
})();
</script>
"""


def _inject_reload(html_path: Path) -> None:
    """Append the live-reload script to a written plot.html (idempotent).

    Does nothing when the file is absent: a failed run never wrote one, and
    it has already reported why — crashing here would kill the watch loop
    before the author could fix the scenario.

    Args:
        html_path: Path to the plot.html file to patch in place.
    """
    if not html_path.is_file():
        return
    html = html_path.read_text(encoding="utf-8")
    if "__plot_version__" not in html:
        # The LAST </body>: plotly's own output can embed one earlier, and
        # a script injected before the real end of the document may not
        # run. rfind returns -1 when there is none, which would splice the
        # script in before the final character, so append instead.
        cut = html.rfind("</body>")
        if cut == -1:
            html += _RELOAD_SCRIPT
        else:
            html = html[:cut] + _RELOAD_SCRIPT + html[cut:]
        html_path.write_text(html, encoding="utf-8")


def _serve(out_dir: Path, version: list[int]) -> "http.server.ThreadingHTTPServer":
    """Serve ``out_dir`` on a free localhost port; expose the reload version.

    ``version`` is a one-element list shared with the watch loop — the handler
    reads ``version[0]`` so a re-run can bump it without restarting the server.

    Args:
        out_dir: Directory to serve as static files (contains plot.html).
        version: One-element list; version[0] is polled by the injected
            reload script and bumped by the watch loop after each re-run.

    Returns:
        The running server (already serving in a daemon thread).
    """
    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/__plot_version__":
                body = str(version[0]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, *args):  # silence per-request logging
            pass

    handler = functools.partial(Handler, directory=str(out_dir))
    # Threading: a single-threaded server blocks on one slow request,
    # and the page polls for a version bump while also fetching the
    # plot — so one stalled fetch could freeze the reload.
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _watch_loop(
    scenario: str,
    out_dir: Path,
    plot: bool,
    plot_format: str,
    tick_every: int | None = None,
    discard_answers: bool = False,
) -> int:
    """Re-run ``scenario`` whenever its file is saved, until interrupted.

    With an HTML plot, also serve it on localhost and live-reload the browser
    on each successful re-run; otherwise just regenerate the files in place.

    Args:
        scenario: Path to the scenario YAML file being watched.
        out_dir: Directory each re-run writes into (overwritten in place).
        plot: Whether to also write (and, if html, serve) a plot.
        plot_format: Plot file format (e.g. "html", "png").
        tick_every: Plot gridline spacing in periods. Defaults to one year.
        discard_answers: Go ahead even if it deletes saved model answers.

    Returns:
        Exit code: 0 (Ctrl-C is the normal way to stop watching).
    """
    # st_mtime_ns, matching what _changed returns and compares — seeding
    # this with float seconds made the two never equal, so the loop
    # re-ran once at startup without anyone saving anything.
    try:
        last_mtime = Path(scenario).stat().st_mtime_ns
    except FileNotFoundError:
        # An editor that saves by rename-and-replace can make the file
        # vanish for a moment. _changed already tolerates that; this stat
        # sits outside the loop's handlers, so it has to as well.
        last_mtime = 0
    serve = plot and plot_format == "html"
    server = None
    version = [0]
    if serve:
        plot_path = out_dir / "plot.html"
        _inject_reload(plot_path)
        server = _serve(out_dir, version)
        url = f"http://127.0.0.1:{server.server_address[1]}/plot.html"
        webbrowser.open(url)
        print(f"serving plot at {url} — it reloads on every save.")
    print("watching for changes — edit the scenario and save, or Ctrl-C to stop.")
    try:
        while True:
            time.sleep(0.5)
            changed, last_mtime = _changed(scenario, last_mtime)
            if (
                changed
                and _run_once(
                    scenario, out_dir, plot, plot_format,
                    tick_every=tick_every, discard_answers=discard_answers,
                ) == 0
                and serve
            ):
                _inject_reload(out_dir / "plot.html")
                version[0] += 1  # tells the open page to reload
    except KeyboardInterrupt:
        print("\nstopped watching.")
        return 0
    finally:
        if server is not None:
            server.shutdown()
            # Releases the listening socket; without it the port stays
            # bound for the rest of the process.
            server.server_close()
