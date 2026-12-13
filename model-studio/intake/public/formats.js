export const types = {
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
  mp4: 'video/mp4',
  mov: 'video/quicktime',
  webm: 'video/webm',
};
export const maxCount = 20,
  maxBytes = 500 * 1024 ** 2,
  maxTotal = 1024 ** 3;
export function extension(name) {
  const ext = name.split('.').pop().toLowerCase();
  return name.includes('.') && Object.hasOwn(types, ext) ? ext : '';
}
export function sizeLabel(bytes) {
  return bytes < 1024 ** 2 ? Math.ceil(bytes / 1024) + ' KB' : (bytes / 1024 ** 2).toFixed(1) + ' MB';
}
