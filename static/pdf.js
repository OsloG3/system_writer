// Client-side "Download PDF" for a whole bidding system.
//
// Builds a PDF of the node structure (every section, recursively) plus the
// text-only sections, and triggers a browser download. Nothing is uploaded or
// stored on the server: jsPDF and a Unicode font are pulled from a CDN on
// demand and the file is generated in the page.
//
// The font matters: jsPDF's built-in fonts cannot render the bridge suit
// symbols (♣ ♦ ♥ ♠), so we embed DejaVu Sans, which covers them, and color the
// suits exactly like the rest of the site (clubs/spades green, diamonds/hearts
// red).

const PDF_JSPDF_URL =
    "https://cdn.jsdelivr.net/npm/jspdf@2.5.2/dist/jspdf.umd.min.js";
const PDF_FONT_REG_URL =
    "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans.ttf";
const PDF_FONT_BOLD_URL =
    "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans-Bold.ttf";
const PDF_FONT = "DejaVuSans";

// Load jsPDF once, on demand.
let pdfLibPromise = null;
function loadJsPDF() {
    if (window.jspdf && window.jspdf.jsPDF)
        return Promise.resolve(window.jspdf.jsPDF);
    if (pdfLibPromise) return pdfLibPromise;
    pdfLibPromise = new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = PDF_JSPDF_URL;
        s.onload = () => resolve(window.jspdf.jsPDF);
        s.onerror = () => {
            pdfLibPromise = null;
            reject(new Error("could not load the PDF library"));
        };
        document.head.appendChild(s);
    });
    return pdfLibPromise;
}

// Fetch a TTF and cache it as base64 for jsPDF's virtual file system.
const pdfFontCache = {};
async function loadPdfFont(url, name) {
    if (pdfFontCache[name]) return pdfFontCache[name];
    const res = await fetch(url);
    if (!res.ok) throw new Error("could not load the PDF font");
    const bytes = new Uint8Array(await res.arrayBuffer());
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    pdfFontCache[name] = btoa(binary);
    return pdfFontCache[name];
}

// Split a string into runs, isolating suit symbols so they can be colored.
function pdfSuitRuns(text) {
    const runs = [];
    let buf = "";
    for (const ch of String(text)) {
        if (ch === "♣" || ch === "♦" || ch === "♥" || ch === "♠") {
            if (buf) {
                runs.push({ text: buf, suit: false });
                buf = "";
            }
            runs.push({ text: ch, suit: true });
        } else {
            buf += ch;
        }
    }
    if (buf) runs.push({ text: buf, suit: false });
    return runs;
}

function pdfSuitColor(ch) {
    return ch === "♦" || ch === "♥" ? [192, 0, 0] : [0, 128, 0];
}

// Build and download the PDF for the given tree.
async function downloadSystemPdf() {
    const tree = window.currentTree;
    if (!tree || !tree.roots || tree.roots.length === 0) {
        showToast("This system is empty — nothing to export", true);
        return;
    }
    showToast("Preparing PDF…");
    try {
        const jsPDF = await loadJsPDF();
        const [reg, bold] = await Promise.all([
            loadPdfFont(PDF_FONT_REG_URL, "DejaVuSans.ttf"),
            loadPdfFont(PDF_FONT_BOLD_URL, "DejaVuSans-Bold.ttf"),
        ]);
        const doc = new jsPDF({ unit: "pt", format: "a4" });
        doc.addFileToVFS("DejaVuSans.ttf", reg);
        doc.addFont("DejaVuSans.ttf", PDF_FONT, "normal");
        doc.addFileToVFS("DejaVuSans-Bold.ttf", bold);
        doc.addFont("DejaVuSans-Bold.ttf", PDF_FONT, "bold");
        buildSystemPdf(doc, tree);
        const name =
            (tree.name || "system").replace(/[^\w\- ]+/g, "").trim() || "system";
        doc.save(name + ".pdf");
    } catch (e) {
        console.error(e);
        showToast("Could not create the PDF", true);
    }
}

function buildSystemPdf(doc, tree) {
    const pageW = doc.internal.pageSize.getWidth();
    const pageH = doc.internal.pageSize.getHeight();
    const marginX = 48;
    const marginTop = 56;
    const marginBottom = 56;
    const contentWidth = pageW - marginX * 2;
    const bottomLimit = pageH - marginBottom;

    const INK = [22, 21, 18];
    const GRAY = [85, 83, 79];
    const LGRAY = [120, 118, 114];

    const INDENT = 20; // per-level indentation
    const NAME_GAP = 14; // gap between the name column and the description tab stop
    const NODE_LINE_H = 14;

    const cur = { y: marginTop };
    function newPageIfNeeded(h) {
        if (cur.y + h > bottomLimit) {
            doc.addPage();
            cur.y = marginTop;
        }
    }

    // Rich, word-wrapped text with per-run font/size/color (suits colored).
    // segments: [{ text, style, size, color }]. Advances cur.y.
    function drawRich(segments, x, maxW, lineH) {
        const right = x + maxW;
        let cx = x;
        newPageIfNeeded(lineH);
        for (const s of segments) {
            if (!s.text) continue;
            const style = s.style || "normal";
            const size = s.size || 10.5;
            const color = s.color || INK;
            doc.setFont(PDF_FONT, style);
            doc.setFontSize(size);
            const words = String(s.text).split(/\s+/).filter((w) => w.length);
            const spaceW = doc.getTextWidth(" ");
            for (const w of words) {
                const ww = doc.getTextWidth(w);
                if (cx > x && cx + ww > right) {
                    cx = x;
                    cur.y += lineH;
                    newPageIfNeeded(lineH);
                }
                let rx = cx;
                for (const run of pdfSuitRuns(w)) {
                    doc.setFont(PDF_FONT, style);
                    doc.setFontSize(size);
                    const c = run.suit ? pdfSuitColor(run.text) : color;
                    doc.setTextColor(c[0], c[1], c[2]);
                    doc.text(run.text, rx, cur.y);
                    rx += doc.getTextWidth(run.text);
                }
                cx += ww + spaceW;
            }
        }
        cur.y += lineH;
    }

    // Free text (text sections, notes): line-based, "- " lines become bullets.
    function drawTextBlock(text, x, maxW, opts) {
        const size = opts.size || 10.5;
        const color = opts.color || INK;
        const lineH = opts.lineH || 14;
        const lines = String(text == null ? "" : text).split("\n");
        for (const line of lines) {
            const bullet = line.match(/^\s*[-•]\s+(.*)$/);
            if (bullet) {
                newPageIfNeeded(lineH);
                doc.setFont(PDF_FONT, "normal");
                doc.setFontSize(size);
                doc.setTextColor(color[0], color[1], color[2]);
                doc.text("•", x, cur.y);
                drawRich(
                    [{ text: bullet[1], size, color }],
                    x + 12,
                    maxW - 12,
                    lineH,
                );
            } else if (line.trim() === "") {
                cur.y += lineH * 0.6;
                newPageIfNeeded(lineH);
            } else {
                drawRich([{ text: line, size, color }], x, maxW, lineH);
            }
        }
    }

    // Draw a node name as a single suit-colored bold line at x; returns its
    // width so a description can be placed inline right after it.
    function drawName(text, x, size) {
        size = size || 11;
        let rx = x;
        for (const run of pdfSuitRuns(text)) {
            doc.setFont(PDF_FONT, "bold");
            doc.setFontSize(size);
            const c = run.suit ? pdfSuitColor(run.text) : INK;
            doc.setTextColor(c[0], c[1], c[2]);
            doc.text(run.text, rx, cur.y);
            rx += doc.getTextWidth(run.text);
        }
        return rx - x;
    }

    // Render a sibling group with a shared description tab stop: every name
    // sits at the level indent and every description starts at the same
    // column (just past the longest name in the group), so descriptions line
    // up across the subtree at that level.
    function renderChildren(children, depth) {
        if (!children || !children.length) return;
        const indentX = marginX + Math.min(depth, 8) * INDENT;
        doc.setFont(PDF_FONT, "bold");
        doc.setFontSize(11);
        let maxNameW = 0;
        for (const c of children) {
            const w = doc.getTextWidth(c.name || "");
            if (w > maxNameW) maxNameW = w;
        }
        // Don't let a long name push the description column off the page.
        maxNameW = Math.min(maxNameW, contentWidth * 0.5);
        let descX = indentX + maxNameW + NAME_GAP;
        const minDescW = contentWidth * 0.4;
        if (descX > marginX + contentWidth - minDescW)
            descX = marginX + contentWidth - minDescW;
        for (const c of children) renderNode(c, depth, descX);
    }

    function renderNode(node, depth, descX) {
        if (node.type === "text") {
            newPageIfNeeded(40);
            drawRich(
                [{ text: node.name || "Untitled", style: "bold", size: 14, color: INK }],
                marginX,
                contentWidth,
                18,
            );
            doc.setDrawColor(214, 212, 208);
            doc.setLineWidth(0.5);
            doc.line(marginX, cur.y - 4, marginX + contentWidth, cur.y - 4);
            cur.y += 6;
            if (node.text && node.text.trim()) {
                drawTextBlock(node.text, marginX, contentWidth, {
                    size: 10.5,
                    color: INK,
                    lineH: 14,
                });
            }
            cur.y += 4;
            return;
        }

        const name = (node.name || "").trim();
        const desc = (node.description || "").trim();
        const children = node.children || [];

        if (depth === 0) {
            newPageIfNeeded(40);
            // Section heading with its description inline on the same line.
            const nameW = drawName(node.name || "Untitled", marginX, 14);
            if (desc) {
                let descX = marginX + nameW + NAME_GAP;
                const minDescW = contentWidth * 0.4;
                if (descX > marginX + contentWidth - minDescW)
                    descX = marginX + contentWidth - minDescW;
                drawRich(
                    [{ text: desc, size: 10.5, color: GRAY }],
                    descX,
                    marginX + contentWidth - descX,
                    16,
                );
            } else {
                cur.y += 18;
            }
            doc.setDrawColor(214, 212, 208);
            doc.setLineWidth(0.5);
            doc.line(marginX, cur.y - 6, marginX + contentWidth, cur.y - 6);
            cur.y += 4;
            if (node.notes && node.notes.trim())
                drawTextBlock(node.notes, marginX + 10, contentWidth - 10, {
                    size: 9.5,
                    color: LGRAY,
                    lineH: 12,
                });
            renderChildren(children, 1);
        } else {
            const indent = Math.min(depth, 8) * INDENT;
            const indentX = marginX + indent;
            if (name || desc) {
                newPageIfNeeded(NODE_LINE_H);
                if (name) drawName(node.name, indentX);
                if (desc) {
                    // Description starts at the shared tab stop, on the same
                    // first line as the name, and wraps within its column.
                    drawRich(
                        [{ text: desc, size: 10.5, color: GRAY }],
                        descX,
                        marginX + contentWidth - descX,
                        NODE_LINE_H,
                    );
                } else {
                    cur.y += NODE_LINE_H;
                }
            }
            if (node.notes && node.notes.trim())
                drawTextBlock(node.notes, indentX + 10, contentWidth - indent - 10, {
                    size: 9.5,
                    color: LGRAY,
                    lineH: 12,
                });
            renderChildren(children, depth + 1);
        }
    }

    // Title
    doc.setFont(PDF_FONT, "bold");
    doc.setFontSize(22);
    doc.setTextColor(INK[0], INK[1], INK[2]);
    const title = tree.name || "Bidding System";
    const titleLines = doc.splitTextToSize(title, contentWidth);
    doc.text(titleLines, marginX, cur.y);
    cur.y += titleLines.length * 26 + 6;
    doc.setDrawColor(180, 178, 174);
    doc.setLineWidth(0.8);
    doc.line(marginX, cur.y - 8, marginX + contentWidth, cur.y - 8);
    cur.y += 8;

    tree.roots.forEach((r, i) => {
        if (i > 0) cur.y += 14;
        renderNode(r, 0);
    });

    // Page numbers
    const n = doc.getNumberOfPages();
    for (let i = 1; i <= n; i++) {
        doc.setPage(i);
        doc.setFont(PDF_FONT, "normal");
        doc.setFontSize(8.5);
        doc.setTextColor(150, 148, 144);
        doc.text(`Page ${i} of ${n}`, pageW / 2, pageH - 28, { align: "center" });
    }
}