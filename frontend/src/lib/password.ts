/**
 * A rough, dependency-free password strength estimate for the change/reset password forms. It only
 * guides people towards longer, more varied passwords; the API enforces the real rule (≥ 8
 * characters, different from the current one).
 */
export type PasswordStrength = { score: 0 | 1 | 2 | 3 | 4; label: string; hint: string };

const COMMON = new Set([
  "password",
  "password1",
  "12345678",
  "123456789",
  "qwertyui",
  "iloveyou",
  "driftwise",
  "letmein1",
  "admin123",
]);

export const MIN_PASSWORD_LENGTH = 8;

export function passwordStrength(password: string): PasswordStrength {
  if (!password)
    return { score: 0, label: "", hint: `At least ${MIN_PASSWORD_LENGTH} characters.` };
  if (password.length < MIN_PASSWORD_LENGTH)
    return {
      score: 0,
      label: "Too short",
      hint: `At least ${MIN_PASSWORD_LENGTH} characters.`,
    };
  if (COMMON.has(password.toLowerCase()) || /^(.)\1+$/.test(password))
    return { score: 1, label: "Weak", hint: "This password is easy to guess." };
  const classes = [/[a-z]/, /[A-Z]/, /\d/, /[^A-Za-z0-9]/].filter((re) => re.test(password)).length;
  let score = 1;
  if (password.length >= 12) score++;
  if (password.length >= 16) score++;
  if (classes >= 3) score++;
  const s = Math.min(4, score) as PasswordStrength["score"];
  const labels = ["Too short", "Weak", "Fair", "Good", "Strong"] as const;
  return {
    score: s,
    label: labels[s],
    hint:
      s >= 4
        ? "Long and varied — nice."
        : "Longer is stronger: try a passphrase of a few unrelated words.",
  };
}

/** A random 16-character password for admin resets (letters, digits, a few symbols). */
export function generatePassword(length = 16): string {
  const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789-_!@#%";
  const bytes = new Uint32Array(length);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => alphabet[b % alphabet.length]).join("");
}
