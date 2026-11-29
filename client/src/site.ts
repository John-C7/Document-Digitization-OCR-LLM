// Facts about the project, in one place. Everything here comes from the published papers;
// measured numbers do not live here (they come from src/data/results.json).

export const site = {
  title: 'Digitizing Handwritten Documents with Ensemble OCR and LLM Post-Correction',
  shortTitle: 'docdigitize',
  venue: 'Journal of Information Technology and Sciences, 11(1), 2025 · DigitalXplore Proceedings',
  authors: ['Priya Nandihal', 'John Charles JT', 'Alan Albuquerque', 'Akhil Pendyala', 'Chathur BR'],
  affiliation: '',
  licence: '', // [HAND] set once a LICENSE file exists (see specs/007 SC-007-05)
  version: '3.0.0',
  links: {
    paper: 'https://matjournals.net/engineering/index.php/JOITS/article/download/1367/2082',
    paperPage: 'https://matjournals.net/engineering/index.php/JOITS/article/view/1367',
    implementation: 'https://digitalxplore.org/proceeding.php?pid=3076',
    implementationAbstract: 'https://digitalxplore.org/abstract.php?pdf_id=11461',
    code: 'https://github.com/John-C7/Document-Digitization-OCR-LLM',
  },
  evalCommand: 'uv run --project backend python eval/run_eval.py',
} as const;

export interface Paper {
  key: string;
  title: string;
  venue: string;
  url: string;
  bibtex: string;
}

const bibAuthors = 'Nandihal, Priya and JT, John Charles and Albuquerque, Alan and Pendyala, Akhil and BR, Chathur';

export const papers: Paper[] = [
  {
    key: 'nandihal2025comprehensive',
    title: 'Comprehensive Study on Digitization of Handwritten Documents using OCR and LLM',
    venue: 'Journal of Information Technology and Sciences (JOITS), vol. 11, no. 1, pp. 17–23, 2025',
    url: 'https://matjournals.net/engineering/index.php/JOITS/article/view/1367',
    bibtex: `@article{nandihal2025comprehensive,
  title   = {Comprehensive Study on Digitization of Handwritten Documents using OCR and LLM},
  author  = {${bibAuthors}},
  journal = {Journal of Information Technology and Sciences},
  volume  = {11},
  number  = {1},
  pages   = {17--23},
  year    = {2025},
  month   = jan,
  url     = {https://matjournals.net/engineering/index.php/JOITS/article/view/1367}
}`,
  },
  {
    key: 'nandihal-implementation',
    title: 'Implementation of a Handwritten Document Digitization System Using Ensemble OCR and LLM Enhancement',
    venue: 'DigitalXplore Proceedings',
    url: 'https://digitalxplore.org/proceeding.php?pid=3076',
    bibtex: `@inproceedings{nandihal-implementation,
  title     = {Implementation of a Handwritten Document Digitization System Using Ensemble OCR and LLM Enhancement},
  author    = {${bibAuthors}},
  booktitle = {DigitalXplore Proceedings},
  url       = {https://digitalxplore.org/proceeding.php?pid=3076},
  note      = {Abstract: https://digitalxplore.org/abstract.php?pdf_id=11461}
}`,
  },
];

// Numbers reported in the original papers (v1/v2 systems, their own test data).
// Shown in their own labelled table and never mixed with the reproduced results.
export const reported = {
  source: 'Reported in the original papers',
  rows: [
    { measure: 'CER', condition: 'Individual OCR engine', value: 0.15 },
    { measure: 'CER', condition: 'Ensemble OCR', value: 0.07 },
    { measure: 'CER', condition: 'Ensemble OCR + LLM enhancement', value: 0.05 },
    { measure: 'WER', condition: 'Before LLM enhancement', value: 0.25 },
    { measure: 'WER', condition: 'After LLM enhancement', value: 0.08 },
  ],
} as const;

// The bundled samples (mirrors backend SAMPLES so the project page works without the backend).
export const samples = [
  { id: 'sample_2_line', title: 'Single cursive line', description: 'One line of joined-up handwriting. The quickest way to compare the engines.' },
  { id: 'sample_1', title: 'Short note, five lines', description: 'Pencil on white paper, mixed print and cursive, with a list at the end.' },
  { id: 'sample_2', title: 'Full page of cursive', description: 'Eleven lines of prose with punctuation, quotes and contractions.' },
] as const;
