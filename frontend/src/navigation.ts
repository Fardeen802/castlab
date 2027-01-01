export const imageModels = ['ANN', 'CNN', 'ResNet', 'EfficientNet', 'ConvNeXt'] as const;
export const sequenceModels = ['SimpleRNN', 'LSTM', 'GRU'] as const;
export const gates = ['AND', 'OR', 'XOR'] as const;
export type View = 'ViT' | 'Scratch' | 'News NER' | typeof imageModels[number] | typeof sequenceModels[number] | typeof gates[number] | "GPT-2" | "Dashboard" | 'Testing' | 'Exploration' | 'Metrics';
export const modelNames: Record<string, string> = { ViT:'Vision Transformer', ANN:'ANN', CNN:'Custom CNN', ResNet:'Custom ResNet', EfficientNet:'EfficientNet-B0', ConvNeXt:'ConvNeXt-Tiny', SimpleRNN:'Simple RNN', LSTM:'LSTM', GRU:'GRU' };
export function pageTitle(view: View) {
  if (imageModels.some(model => model === view)) return 'Model training';
  if (sequenceModels.some(model => model === view)) return 'Temperature forecasting';
  if (gates.some(model => model === view)) return `${view} gate playground`;
  if (view === 'News NER') return 'NLP Models';
  const titles: Partial<Record<View,string>> = {ViT:'Vision Transformer', Scratch:'Transformer from Scratch', 'GPT-2':'Summarisation NLP', Dashboard:'Dashboard', Testing:'Image prediction', Exploration:'Dataset exploration', Metrics:'Model comparison'};
  return titles[view] ?? view;
}
