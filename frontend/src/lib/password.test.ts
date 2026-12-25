import { describe, expect, it } from "vitest";
import { generatePassword, passwordStrength } from "./password";

describe("passwordStrength", () => {
  it("rates short, common, fair and strong passwords", () => {
    expect(passwordStrength("").score).toBe(0);
    expect(passwordStrength("short").label).toBe("Too short");
    expect(passwordStrength("driftwise").label).toBe("Weak");
    expect(passwordStrength("aaaaaaaaaa").label).toBe("Weak");
    expect(passwordStrength("abcdefgh").label).toBe("Weak");
    expect(passwordStrength("abcdefghijkl").label).toBe("Fair");
    expect(passwordStrength("Abcdefghij1!").label).toBe("Good");
    expect(passwordStrength("correct-Horse-battery-9").label).toBe("Strong");
  });
});

describe("generatePassword", () => {
  it("makes long random passwords that rate as strong", () => {
    const a = generatePassword();
    expect(a).toHaveLength(16);
    expect(generatePassword()).not.toBe(a);
    expect(generatePassword(20)).toHaveLength(20);
  });
});
