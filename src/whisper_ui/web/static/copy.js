// Copies text. Browsers offer navigator.clipboard only over HTTPS and on
// localhost, and this app is often served over plain HTTP on a local network.
window.whisperCopy = function (text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text);
  }
  var ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.left = '-9999px';
  document.body.appendChild(ta);
  ta.select();
  var copied = document.execCommand('copy');
  document.body.removeChild(ta);
  return copied ? Promise.resolve() : Promise.reject(new Error('copy refused'));
};
