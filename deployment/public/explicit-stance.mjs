// A small set of explicit claims about climate change itself.
// Full-statement matches keep quotations, rebuttals, and mixed claims on the model path.
const rules = [
  ['Against', /^(?:मुझे|हमें) नहीं लगता कि जलवायु परिवर्तन (?:चिंता की बात|एक गंभीर समस्या|गंभीर खतरा) है$/u],
  ['Against', /^जलवायु परिवर्तन (?:कोई खतरा|चिंता की बात|एक गंभीर समस्या|गंभीर खतरा) नहीं है$/u],
  ['Against', /^(?:আমার মতে )?জলবায়ু পরিবর্তন নিয়ে (?:চিন্তার|উদ্বেগের) কোনো কারণ নেই$/u],
  ['Against', /^জলবায়ু পরিবর্তন (?:কোনো হুমকি|একটি গুরুতর সমস্যা) নয়$/u],
  ['Against', /^(?:i (?:do not|don't) think climate change is (?:a cause for concern|a serious problem|a real threat)|climate change is not (?:a cause for concern|a serious problem|a real threat|a real concern))$/u],
  ['No clear stance', /^(?:शुक्रवार|सोमवार|मंगलवार|बुधवार|गुरुवार|शनिवार|रविवार) की कक्षा में जलवायु परिवर्तन पर चर्चा होगी$/u],
  ['No clear stance', /^(?:শুক্রবার|সোমবার|মঙ্গলবার|বুধবার|বৃহস্পতিবার|শনিবার|রবিবার)ের ক্লাসে জলবায়ু পরিবর্তন নিয়ে আলোচনা হবে$/u],
  ['No clear stance', /^the class will discuss climate change on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)$/u],
];

export function detectExplicitStance(text) {
  const normalized = text.normalize('NFC').trim().toLowerCase()
    .replace(/’/gu, "'").replace(/\s+/gu, ' ').replace(/[.!।]+$/u, '');
  return rules.find(([, pattern]) => pattern.test(normalized))?.[0];
}
