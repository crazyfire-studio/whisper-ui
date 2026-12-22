// Search and playback for the transcript lines of _transcript_lines.html, shared
// by the viewer and the shared page. Matches are highlighted in place rather than
// filtered, so the lines keep their context; previous and next step through
// them. Only the lines that change are touched, which keeps long transcripts
// responsive; above the server's segment limit the search runs on Enter only.
(function () {
  var escapeHtml = function (s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  };
  var escapeRegex = function (s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); };

  window.whisperHighlight = function (text, query) {
    var q = String(query || '').trim();
    if (!q) return escapeHtml(text);
    return text.split(new RegExp('(' + escapeRegex(q) + ')', 'gi')).map(function (part, i) {
      return i % 2 === 0 ? escapeHtml(part) : '<mark>' + escapeHtml(part) + '</mark>';
    }).join('');
  };

  // `labels` carries the count texts; `live` is false when the search should
  // wait for Enter.
  window.transcriptSearch = function (labels, live) {
    // Kept outside the component so Alpine does not make every line reactive.
    var cache = null;
    return {
      query: '',
      applied: '',
      matches: [],
      current: -1,
      lines: function () {
        if (!cache) {
          cache = Array.prototype.map.call(document.querySelectorAll('.segment .segment-text'), function (textEl) {
            return { el: textEl.closest('.segment'), textEl: textEl, raw: textEl.textContent, lower: textEl.textContent.toLowerCase() };
          });
        }
        return cache;
      },
      onInput: function () { if (live) this.applySearch(); },
      onEnter: function (backwards) {
        if (this.applied !== this.query.trim()) this.applySearch();
        else this.step(backwards ? -1 : 1);
      },
      clearSearch: function () { this.query = ''; this.applySearch(); },
      applySearch: function () {
        var lines = this.lines();
        this.matches.forEach(function (i) { lines[i].textEl.textContent = lines[i].raw; });
        var q = this.query.trim(), lower = q.toLowerCase(), found = [];
        if (q) {
          // Read every line first, then write the highlights: reading layout
          // (offsetParent) after each write would force a reflow per match.
          lines.forEach(function (line, i) {
            // Lines a speaker filter hides are left out.
            if (line.lower.indexOf(lower) >= 0 && line.el.offsetParent !== null) found.push(i);
          });
          found.forEach(function (i) { lines[i].textEl.innerHTML = window.whisperHighlight(lines[i].raw, q); });
        }
        this.applied = q;
        this.matches = found;
        this.current = -1;
        if (found.length) this.goTo(0);
        var store = window.Alpine && Alpine.store('viewer');
        if (store) store.hits = found.map(function (i) { return parseFloat(lines[i].el.dataset.start); });
      },
      step: function (delta) {
        if (this.matches.length) this.goTo((this.current + delta + this.matches.length) % this.matches.length);
      },
      goTo: function (k) {
        var lines = this.lines();
        if (this.current >= 0) {
          var previous = lines[this.matches[this.current]].textEl.querySelector('mark.is-current');
          if (previous) previous.classList.remove('is-current');
        }
        this.current = k;
        this.activeIdx = this.matches[k];
        var line = lines[this.matches[k]];
        var mark = line.textEl.querySelector('mark');
        if (mark) mark.classList.add('is-current');
        line.el.scrollIntoView({ block: 'center' });
      },
      countText: function () {
        if (!this.applied) return live ? '' : labels.onEnter;
        if (!this.matches.length) return labels.none;
        return labels.count.replace('{n}', this.current + 1).replace('{total}', this.matches.length);
      }
    };
  };

  // Playback for the lines: marks the one being spoken and, while `follows()`
  // is true, keeps it in view. `activeIdx` is the line the reader is at: the
  // one followed or jumped to, a search match included.
  window.transcriptPlayback = function (follows) {
    var media = function () { return document.getElementById('media-player'); };
    return {
      currentSegIdx: -1,
      activeIdx: 0,
      _segments: [],
      _lastScrollTime: 0,
      initPlayer: function () {
        var player = media();
        if (!player) return;
        this._segments = Array.prototype.map.call(document.querySelectorAll('.segment[data-start]'), function (el) {
          return { start: parseFloat(el.dataset.start), end: parseFloat(el.dataset.end) };
        });
        var self = this;
        player.addEventListener('timeupdate', function () { self._onTimeUpdate(player.currentTime); });
      },
      // Index of the line spoken at `t`, or -1 between lines. Of lines that
      // start together it is the last, unless the reader is at another of them.
      _lineAt: function (t) {
        var segs = this._segments, idx = -1, lo = 0, hi = segs.length - 1;
        while (lo <= hi) {
          var mid = (lo + hi) >> 1;
          if (segs[mid].start <= t) { idx = mid; lo = mid + 1; }
          else { hi = mid - 1; }
        }
        var active = segs[this.activeIdx];
        if (idx >= 0 && active && active.start === segs[idx].start && t <= active.end) return this.activeIdx;
        return idx >= 0 && t > segs[idx].end ? -1 : idx;
      },
      _onTimeUpdate: function (t) {
        var idx = this._lineAt(t);
        if (idx === this.currentSegIdx) return;
        this.currentSegIdx = idx;
        if (idx < 0 || !follows()) return;
        this.activeIdx = idx;
        var now = Date.now();
        if (now - this._lastScrollTime < 1000) return;
        this._lastScrollTime = now;
        var el = document.querySelector('[data-seg-idx="' + idx + '"]');
        if (el && el.offsetParent !== null) el.scrollIntoView({ block: 'center', behavior: 'smooth' });
      },
      seekToLine: function (idx) {
        var player = media();
        if (!player) return;
        this.activeIdx = idx;
        player.currentTime = this._segments[idx].start;
        player.play();
      },
      togglePlayPause: function () {
        var player = media();
        if (!player) return;
        if (player.paused) player.play(); else player.pause();
      },
      seekDelta: function (delta) {
        var player = media();
        if (player) player.currentTime = Math.max(0, player.currentTime + delta);
      }
    };
  };
})();
