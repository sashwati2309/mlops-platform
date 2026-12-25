import { describe, expect, it } from "vitest";
import { checkUploadFile } from "./csv";

describe("checkUploadFile", () => {
  it("accepts what the API accepts: .csv, .txt (any case) and no extension", () => {
    for (const name of ["a.csv", "A.CSV", "b.txt", "data", "weird.name.csv"])
      expect(checkUploadFile(new File(["x"], name)), name).toBeNull();
  });

  it("refuses other extensions and oversized files", () => {
    expect(checkUploadFile(new File(["x"], "model.pkl"))).toMatch(/not \.pkl/);
    const big = new File(["x"], "big.csv");
    Object.defineProperty(big, "size", { value: 6 * 1024 * 1024 });
    expect(checkUploadFile(big, 5)).toMatch(/6\.0 MB; the server accepts up to 5 MB/);
    expect(checkUploadFile(big)).toBeNull();
  });
});
