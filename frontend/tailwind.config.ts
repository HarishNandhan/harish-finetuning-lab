import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0F172A",
        electric: "#06B6D4",
        acid: "#A3E635",
        coral: "#FB7185",
      },
      boxShadow: {
        panel: "0 18px 45px -20px rgba(15, 23, 42, 0.45)",
      },
      keyframes: {
        rise: {
          "0%": { opacity: "0", transform: "translateY(14px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
      },
      animation: {
        rise: "rise 480ms cubic-bezier(0.2, 0.9, 0.2, 1) both",
      },
    },
  },
  plugins: [],
};

export default config;
