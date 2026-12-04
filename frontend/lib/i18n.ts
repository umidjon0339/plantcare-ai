// UI text in every supported language. Disease names and advice come from the API
// (`?lang=`), so only interface text lives here.

export const LANGUAGES = ["uz", "en"] as const;
export type Lang = (typeof LANGUAGES)[number];
export const DEFAULT_LANG: Lang = "uz";

export type UploadProblem = "type" | "empty" | "size";

const uz = {
  langName: "Oʻzbekcha",
  title: "Oʻsimligingiz sogʻlommi?",
  subtitle: "Barg rasmini yuklang — sunʼiy intellekt kasallikni aniqlashga yordam beradi.",
  steps: ["Rasm yuklang", "Tekshiring", "Natijani oling"],
  status: {
    loading: "Model yuklanmoqda…",
    ready: "Model tayyor",
    error: "Model yuklanmadi",
  },
  upload: {
    drop: "Barg rasmini shu yerga tashlang",
    or: "yoki",
    choose: "Rasm tanlash",
    hint: (mb: number) => `JPG, PNG yoki WebP · ${mb} MB gacha`,
    tip: "Bitta bargni yaqindan, yorugʻda suratga oling",
    change: "Boshqa rasm",
    preview: (name: string) => `Tanlangan rasm: ${name}`,
    problems: {
      type: "Bu rasm formati qoʻllanmaydi. JPG, PNG yoki WebP yuklang.",
      empty: "Fayl boʻsh.",
      size: (mb: number) => `Fayl juda katta. Eng koʻpi ${mb} MB.`,
    },
  },
  analyze: "Tekshirish",
  analyzing: "Tekshirilmoqda…",
  waiting: "Natija shu yerda chiqadi",
  waitingHint: "Chapda rasm tanlang va «Tekshirish» tugmasini bosing.",
  result: {
    healthy: "Sogʻlom",
    disease: "Kasallik belgisi",
    confidence: "Ishonch",
    confidenceNote: "Model bahosi — kafolat emas",
    uncertain: "Natija noaniq. Bitta bargni yaqinroqdan, yaxshi yorugʻda qayta suratga oling.",
    advice: "Nima qilish kerak",
    others: "Boshqa ehtimollar",
    more: "Batafsil",
    less: "Yopish",
    symptoms: "Belgilari",
    sources: "Manbalar",
    again: "Yangi rasm",
  },
  errors: {
    loadFailed: "Modelni yuklab boʻlmadi. Internetni tekshirib, sahifani yangilang.",
    tooManyPixels: "Rasm oʻlchami juda katta (40 megapikseldan koʻp).",
    badImage: "Fayl rasm emas yoki shikastlangan.",
    generic: "Nimadir xato ketdi. Qayta urinib koʻring.",
  },
  retry: "Qayta urinish",
  info: {
    open: "Qanday ishlaydi?",
    close: "Yopish",
    title: "Qanday ishlaydi?",
    how: [
      "Bitta barg rasmini yuklaysiz.",
      "Neyron tarmoq rasmni shu brauzerning oʻzida tahlil qiladi — rasm hech qayerga yuborilmaydi.",
      "Eng ehtimolli holat, ishonch darajasi va maslahatlar koʻrsatiladi.",
    ],
    knows: "Nimalarni taniydi",
    firstLoad: "Model birinchi ochilishda bir marta yuklanadi, keyin brauzer xotirasidan tez ochiladi.",
    conditions: (n: number) => `${n} ta holat`,
    limitsTitle: "Bilish kerak",
    limits: [
      "Laboratoriya rasmlarida oʻrgatilgan: daladagi rasmlarda xato koʻproq boʻladi.",
      "Faqat roʻyxatdagi holatlarni taniydi — boshqa rasmga ham shulardan birini aytadi.",
      "Bu agronom tashxisi emas. Muhim qarorlar uchun mutaxassisga murojaat qiling.",
    ],
  },
  disclaimer: "Rasm qurilmangizdan chiqmaydi · Faqat taʼlim maqsadida, agronom tashxisi emas.",
};

type Dictionary = typeof uz;

const en: Dictionary = {
  langName: "English",
  title: "Is your plant healthy?",
  subtitle: "Upload a leaf photo and AI will help spot possible diseases.",
  steps: ["Upload a photo", "Check it", "Get the result"],
  status: {
    loading: "Loading model…",
    ready: "Model ready",
    error: "Model failed to load",
  },
  upload: {
    drop: "Drop a leaf photo here",
    or: "or",
    choose: "Choose a photo",
    hint: (mb: number) => `JPG, PNG or WebP · up to ${mb} MB`,
    tip: "One leaf, close up, in good light",
    change: "Another photo",
    preview: (name: string) => `Selected photo: ${name}`,
    problems: {
      type: "This image format is not supported. Use JPG, PNG or WebP.",
      empty: "The file is empty.",
      size: (mb: number) => `The file is too large. The limit is ${mb} MB.`,
    },
  },
  analyze: "Check leaf",
  analyzing: "Checking…",
  waiting: "Your result will appear here",
  waitingHint: "Choose a photo on the left and press “Check leaf”.",
  result: {
    healthy: "Healthy",
    disease: "Disease signs",
    confidence: "Confidence",
    confidenceNote: "Model score, not a guarantee",
    uncertain: "Uncertain result. Retake the photo of a single leaf, closer and in better light.",
    advice: "What to do",
    others: "Other possibilities",
    more: "Details",
    less: "Hide",
    symptoms: "Symptoms",
    sources: "Sources",
    again: "New photo",
  },
  errors: {
    loadFailed: "The model could not be downloaded. Check your connection and reload the page.",
    tooManyPixels: "The image is too large (more than 40 megapixels).",
    badImage: "The file is not an image or is damaged.",
    generic: "Something went wrong. Please try again.",
  },
  retry: "Try again",
  info: {
    open: "How it works",
    close: "Close",
    title: "How it works",
    how: [
      "You upload a photo of one leaf.",
      "A neural network analyses it right here in your browser — the photo is never uploaded.",
      "You see the most likely condition, a confidence score and advice.",
    ],
    knows: "What it recognises",
    firstLoad: "The model downloads once on the first visit; after that it starts fast from the browser cache.",
    conditions: (n: number) => `${n} conditions`,
    limitsTitle: "Good to know",
    limits: [
      "Trained on lab photos: expect more mistakes on field photos.",
      "It only knows the listed conditions and will pick one of them for any image.",
      "Not an agronomist's diagnosis. Ask an expert before important decisions.",
    ],
  },
  disclaimer: "Your photo never leaves your device · Educational use only, not an agronomist.",
};

export const DICTIONARIES: Record<Lang, Dictionary> = { uz, en };
export type { Dictionary };
