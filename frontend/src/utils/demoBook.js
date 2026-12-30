// Generates a real 22-page PDF File matching the demo textbook in the UI spec
// so Dropzone, PageRange, PdfDrawer, /audit-paper/stream, and /map/upload/stream
// all work end-to-end against the real backend without requiring a local file.

export const DEMO_BOOK_FILENAME =
  "Class 10 Social Science — Indian National Movement.pdf";
export const DEMO_BOOK_TOTAL_PAGES = 22;

export const DEMO_PARAGRAPHS = [
  {
    id: "p2-1",
    page: 2,
    section: "Rise of Nationalism",
    text: "The Indian National Congress was founded in 1885. In its early years it worked through petitions and debates, demanding a greater share for Indians in the government of their own country.",
  },
  {
    id: "p5-1",
    page: 5,
    section: "Non-Cooperation Movement",
    text: "In 1920 Gandhi launched the Non-Cooperation Movement. Students left government schools, lawyers gave up their practice and foreign cloth was burnt in public bonfires across the country.",
  },
  {
    id: "p9-1",
    page: 9,
    section: "Simon Commission",
    text: 'The Simon Commission arrived in 1928 without a single Indian member. It was greeted everywhere with black flags and the slogan "Simon, go back".',
  },
  {
    id: "p11-1",
    page: 11,
    section: "Purna Swaraj",
    text: "At the Lahore session of December 1929, the Congress declared Purna Swaraj, or complete independence, as its goal. 26 January 1930 was celebrated as Independence Day.",
  },
  {
    id: "p12-1",
    page: 12,
    section: "Civil Disobedience Movement",
    text: "Gandhi chose salt as the symbol of the Civil Disobedience Movement. The salt tax affected every Indian, rich or poor, because salt was a basic necessity of daily food.",
  },
  {
    id: "p12-2",
    page: 12,
    section: "The Salt March",
    text: "On 12 March 1930, Gandhi began the Salt March from Sabarmati Ashram with 78 followers. After walking about 385 km in 24 days they reached Dandi, where Gandhi broke the salt law on 6 April 1930.",
  },
  {
    id: "p13-1",
    page: 13,
    section: "Salt Satyagraha in Tamil Nadu",
    text: "In Tamil Nadu, C. Rajagopalachari led a salt satyagraha march from Tiruchirappalli to Vedaranyam on the Thanjavur coast and was arrested after making salt.",
  },
  {
    id: "p13-2",
    page: 13,
    section: "Spread of the Movement",
    text: "In Kerala, K. Kelappan led the march to Payyanur. At Dharasana, Sarojini Naidu led a peaceful raid on the salt works, where volunteers were beaten by the police.",
  },
  {
    id: "p15-1",
    page: 15,
    section: "Gandhi-Irwin Pact",
    text: "The Gandhi-Irwin Pact was signed in March 1931. Political prisoners not convicted of violence were released, and people living near the coast were allowed to make salt for their own use.",
  },
  {
    id: "p15-2",
    page: 15,
    section: "Round Table Conferences",
    text: "Gandhi attended the Second Round Table Conference in London in 1931 as the sole representative of the Congress, but returned disappointed when no agreement was reached.",
  },
  {
    id: "p16-1",
    page: 16,
    section: "Poona Pact",
    text: "The Communal Award of 1932 gave separate electorates to the depressed classes. Gandhi fasted in protest, and the Poona Pact was signed with B. R. Ambedkar in September 1932, providing reserved seats instead.",
  },
  {
    id: "p18-1",
    page: 18,
    section: "Quit India Movement",
    text: 'In August 1942 the Congress passed the Quit India resolution in Bombay. Gandhi gave the call "Do or Die", and the top leaders were arrested within hours.',
  },
  {
    id: "p19-1",
    page: 19,
    section: "Social Reform in Tamil Nadu",
    text: "E. V. Ramasamy, known as Periyar, started the Self-Respect Movement in 1925 to oppose caste discrimination and promote equality and rational thinking.",
  },
  {
    id: "p21-1",
    page: 21,
    section: "Making of the Constitution",
    text: "The Constitution guarantees Fundamental Rights in Part III. Article 21 protects life and personal liberty, and Article 32 lets a citizen approach the Supreme Court directly when these rights are violated.",
  },
  {
    id: "p22-1",
    page: 22,
    section: "Chapter Summary",
    text: "The national movement brought together people from every region and class. Mass movements such as Non-Cooperation, Civil Disobedience and Quit India made independence a shared goal.",
  },
];

function wrapText(text, maxChars = 76) {
  const words = text.split(/\s+/);
  const lines = [];
  let line = "";
  for (const w of words) {
    if (!line) {
      line = w;
    } else if (line.length + 1 + w.length <= maxChars) {
      line += " " + w;
    } else {
      lines.push(line);
      line = w;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function escapePdfString(str) {
  return str
    .replace(/[^\x20-\x7e]/g, "-")
    .replace(/\\/g, "\\\\")
    .replace(/\(/g, "\\(")
    .replace(/\)/g, "\\)");
}

function buildPageStream(pageNum) {
  const items = DEMO_PARAGRAPHS.filter((p) => p.page === pageNum);
  const ops = [
    "BT",
    "/F2 10 Tf",
    "56 756 Td",
    `(Class 10 Social Science — Indian National Movement   |   Page No ${pageNum}) Tj`,
    "0 -28 Td",
  ];

  if (items.length === 0) {
    ops.push("/F1 11 Tf");
    ops.push("(This page has illustrations and review exercises only.) Tj");
  } else {
    for (const item of items) {
      ops.push("/F2 13 Tf");
      ops.push(`(${escapePdfString(item.section)}) Tj`);
      ops.push("0 -18 Td");
      ops.push("/F1 11 Tf");
      const lines = wrapText(item.text, 76);
      for (const ln of lines) {
        ops.push(`(${escapePdfString(ln)}) Tj`);
        ops.push("0 -16 Td");
      }
      ops.push("0 -14 Td");
    }
  }
  ops.push("ET");
  return ops.join("\n");
}

function buildMinimalPdfBytes() {
  // Object layout:
  // 1: Catalog
  // 2: Pages
  // 3: Font F1 (Helvetica)
  // 4: Font F2 (Helvetica-Bold)
  // For page i (0..21):
  //   pageObj = 5 + i * 2
  //   contentObj = 6 + i * 2
  const objects = [];
  const pageRefs = [];
  for (let i = 0; i < DEMO_BOOK_TOTAL_PAGES; i++) {
    pageRefs.push(`${5 + i * 2} 0 R`);
  }

  objects.push("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
  objects.push(
    `2 0 obj\n<< /Type /Pages /Kids [${pageRefs.join(" ")}] /Count ${DEMO_BOOK_TOTAL_PAGES} >>\nendobj\n`
  );
  objects.push(
    "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
  );
  objects.push(
    "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n"
  );

  for (let pageNum = 1; pageNum <= DEMO_BOOK_TOTAL_PAGES; pageNum++) {
    const pageObjId = 5 + (pageNum - 1) * 2;
    const contentObjId = pageObjId + 1;
    const stream = buildPageStream(pageNum);
    objects.push(
      `${pageObjId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents ${contentObjId} 0 R >>\nendobj\n`
    );
    objects.push(
      `${contentObjId} 0 obj\n<< /Length ${stream.length} >>\nstream\n${stream}\nendstream\nendobj\n`
    );
  }

  let pdf = "%PDF-1.4\n";
  const offsets = [0];
  for (const obj of objects) {
    offsets.push(pdf.length);
    pdf += obj;
  }
  const xrefOffset = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += "0000000000 65535 f \n";
  for (let i = 1; i <= objects.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`;

  return new TextEncoder().encode(pdf);
}

let cachedBytes = null;

export function createDemoBookFile() {
  if (!cachedBytes) {
    cachedBytes = buildMinimalPdfBytes();
  }
  return new File([cachedBytes], DEMO_BOOK_FILENAME, {
    type: "application/pdf",
    lastModified: 1704067200000,
  });
}
