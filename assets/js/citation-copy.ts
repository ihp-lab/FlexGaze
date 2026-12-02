// Copy BibTeX button. The outcome shows on the button for a moment; the button keeps its name
// (aria-label), so only the polite live region announces it.
(function () {
  var button = document.getElementById("citation-copy") as HTMLElement;
  var status = document.getElementById("citation-copy-status") as HTMLElement;
  var bibtex = document.getElementById("citation-bibtex") as HTMLElement;
  var label = button.textContent;
  var timer: ReturnType<typeof setTimeout> | undefined;

  function done(message: string) {
    button.textContent = message;
    status.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(function () {
      button.textContent = label;
      status.textContent = "";
    }, 3000);
  }

  button.addEventListener("click", function () {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(bibtex.textContent).then(
        function () {
          done("Copied");
        },
        function () {
          done("Copy failed");
        },
      );
      return;
    }
    var range = document.createRange();
    range.selectNodeContents(bibtex);
    var selection = window.getSelection() as Selection;
    selection.removeAllRanges();
    selection.addRange(range);
    done("Selected, copy with your keyboard");
  });
})();
