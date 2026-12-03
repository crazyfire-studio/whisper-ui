// Deletes that can be undone for a few seconds (_undo_snackbar.html). The
// page hides what is being deleted at once and sends the request only when
// the time is up, so undo needs no server support. One delete is pending at
// a time: starting another sends the previous one first. Leaving the page
// sends a pending delete straight away with keepalive, so it is never lost;
// an hx-boost navigation keeps the page alive, and the timer with it.
(function () {
  var hiddenStyle = null;
  var hide = function (selectors) {
    if (!hiddenStyle) {
      hiddenStyle = document.createElement('style');
      document.head.appendChild(hiddenStyle);
    }
    hiddenStyle.textContent = selectors.length ? selectors.join(',') + '{display:none !important}' : '';
  };

  function registerUndoDeleteStore() {
    if (Alpine.store('undoDelete')) return;
    var snackbar = document.getElementById('undo-snackbar');
    var seconds = Number(snackbar && snackbar.dataset.seconds) || 8;
    // What stays hidden: pending deletes, and finished ones until the list
    // refreshes without them.
    var hidden = [];
    var pending = null;
    // What is holding the clock: the pointer over the snackbar, focus inside
    // it. Each is released on its own, and the clock runs only with none.
    var holds = {};
    var held = function () { return Object.keys(holds).length > 0; };
    Alpine.store('undoDelete', {
      // What the snackbar shows: { id, message, paused }.
      current: null,
      seconds: seconds,
      _n: 0,
      // `keys` name what is deleted (job or batch ids) for isPending();
      // `commit(keepalive)` sends the request and returns a promise that
      // rejects when the delete did not happen.
      schedule: function (options) {
        this.flush(false);
        pending = {
          keys: options.keys || [],
          selectors: options.hide || [],
          commit: options.commit,
          remaining: seconds * 1000,
          started: Date.now(),
          timer: null
        };
        hidden = hidden.concat(pending.selectors);
        hide(hidden);
        this.current = { id: ++this._n, message: options.message, paused: false };
        this._start();
        if (held()) this._halt();
      },
      isPending: function (key) {
        return !!(this.current && pending && pending.keys.indexOf(key) >= 0);
      },
      undo: function () {
        if (!pending) return;
        clearTimeout(pending.timer);
        var restored = pending.selectors;
        hidden = hidden.filter(function (s) { return restored.indexOf(s) < 0; });
        hide(hidden);
        pending = null;
        this.current = null;
      },
      // `reason` names the hold ('hover', 'focus'); the clock resumes only
      // when every hold is released.
      pause: function (reason) {
        holds[reason] = true;
        this._halt();
      },
      resume: function (reason) {
        delete holds[reason];
        if (held() || !pending || !this.current || !this.current.paused) return;
        this.current.paused = false;
        this._start();
      },
      _halt: function () {
        if (!pending || !this.current || this.current.paused) return;
        clearTimeout(pending.timer);
        pending.remaining -= Date.now() - pending.started;
        this.current.paused = true;
      },
      _start: function () {
        var self = this;
        pending.started = Date.now();
        pending.timer = setTimeout(function () { self.flush(false); }, Math.max(0, pending.remaining));
      },
      flush: function (keepalive) {
        if (!pending) return;
        clearTimeout(pending.timer);
        var done = pending;
        pending = null;
        this.current = null;
        // Whatever the outcome, this delete's rules come off once the commit
        // settles: on success sendDelete waits for the list to refresh, so a
        // row the server kept (a partial bulk delete) shows again and a
        // deleted one is already gone; on failure everything comes back.
        var unhide = function () {
          hidden = hidden.filter(function (s) { return done.selectors.indexOf(s) < 0; });
          hide(hidden);
        };
        Promise.resolve().then(function () { return done.commit(keepalive); }).then(unhide, unhide);
      }
    });
    window.addEventListener('pagehide', function () { Alpine.store('undoDelete').flush(true); });
  }
  document.addEventListener('alpine:init', registerUndoDeleteStore);
  if (window.Alpine) registerUndoDeleteStore();

  // Resolves once the job list has swapped in the response to a refresh
  // asked for now, or at once on a page without the list. The timeout covers
  // a refresh that never comes back.
  var LIST_REFRESH_TIMEOUT_MS = 10000;
  var afterListRefresh = function () {
    if (!document.getElementById('job-list-wrapper')) return Promise.resolve();
    return new Promise(function (resolve) {
      var xhr = null;
      var isList = function (event) { return event.detail && event.detail.elt && event.detail.elt.id === 'job-list-wrapper'; };
      // Only the request started by this refresh counts: a poll already in
      // flight would bring back rows from before the delete.
      var onBefore = function (event) { if (!xhr && isList(event)) xhr = event.detail.xhr; };
      var onSettle = function (event) { if (xhr && event.detail.xhr === xhr) finish(); };
      var timer = setTimeout(function () { finish(); }, LIST_REFRESH_TIMEOUT_MS);
      function finish() {
        clearTimeout(timer);
        document.body.removeEventListener('htmx:beforeRequest', onBefore);
        document.body.removeEventListener('htmx:afterSettle', onSettle);
        resolve();
      }
      document.body.addEventListener('htmx:beforeRequest', onBefore);
      document.body.addEventListener('htmx:afterSettle', onSettle);
    });
  };

  // A DELETE or POST for commit(): resolves when the server did it and the
  // list has refreshed, and otherwise toasts the failure and rejects, so the
  // item comes back.
  window.sendDelete = function (url, init, keepalive) {
    return fetch(url, Object.assign({ credentials: 'same-origin', keepalive: !!keepalive }, init)).then(function (resp) {
      // A stale session answers with a redirect to the login page.
      if (resp.redirected) { window.location.href = resp.url; return Promise.reject(resp); }
      if (!resp.ok) return Promise.reject(resp);
      var refreshed = afterListRefresh();
      document.body.dispatchEvent(new CustomEvent('refreshJobList'));
      return refreshed.then(function () { return resp; });
    }).catch(function (error) {
      var toasts = window.Alpine && Alpine.store('toasts');
      var snackbar = document.getElementById('undo-snackbar');
      if (toasts && snackbar) toasts.add({ message: snackbar.dataset.failed, type: 'error' });
      return Promise.reject(error);
    });
  };
})();
