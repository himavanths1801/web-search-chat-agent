import test from "node:test";
import assert from "node:assert/strict";
import { chipLabel, cleanTitle, hostnameOf, shorten, MAX_TITLE_CHARS } from "./labels.js";

test("hostname without www", () => {
  assert.equal(hostnameOf("https://www.accuweather.com/en/in/delhi"), "accuweather.com");
  assert.equal(hostnameOf("https://timesofindia.indiatimes.com/x"), "timesofindia.indiatimes.com");
  assert.equal(hostnameOf("not a url"), "not a url");
});

test("strips a trailing site name segment", () => {
  assert.equal(cleanTitle("Delhi Weather Today - Times of India", "https://timesofindia.indiatimes.com/x"), "Delhi Weather Today");
  assert.equal(cleanTitle("Bengaluru Weather | AccuWeather", "https://www.accuweather.com/en/in/bengaluru"), "Bengaluru Weather");
  assert.equal(cleanTitle("Weather in Bangalore – Wikipedia", "https://en.wikipedia.org/wiki/B"), "Weather in Bangalore");
});

test("strips a trailing domain, separated or glued to the title", () => {
  assert.equal(cleanTitle("Delhi forecast | accuweather.com", "https://www.accuweather.com/d"), "Delhi forecast");
  assert.equal(cleanTitle("Delhi forecast - www.accuweather.com", "https://www.accuweather.com/d"), "Delhi forecast");
  assert.equal(cleanTitle("Delhi weatherwww.timesofindia.com", "https://www.timesofindia.com/d"), "Delhi weather");
  assert.equal(cleanTitle("Delhi weather timesofindia.indiatimes.com", "https://timesofindia.indiatimes.com/d"), "Delhi weather");
});

test("two stacked site segments are both removed", () => {
  assert.equal(cleanTitle("Delhi weather - Times of India | timesofindia.indiatimes.com", "https://timesofindia.indiatimes.com/d"), "Delhi weather");
});

test("keeps legitimate dashes and colons in the title", () => {
  assert.equal(cleanTitle("Python 3.14 - What's New", "https://docs.python.org/3/whatsnew"), "Python 3.14 - What's New");
  assert.equal(cleanTitle("Rain: what to expect in Delhi", "https://example.com/a"), "Rain: what to expect in Delhi");
  assert.equal(cleanTitle("Delhi - Mumbai flights", "https://example.com/a"), "Delhi - Mumbai flights");
});

test("a title that is only the domain becomes empty", () => {
  assert.equal(cleanTitle("accuweather.com", "https://www.accuweather.com/"), "");
  assert.equal(cleanTitle("", "https://example.com/"), "");
  assert.equal(cleanTitle(undefined, "https://example.com/"), "");
});

test("long titles are shortened at a word boundary with an ellipsis", () => {
  const long = "Current weather conditions and the seven day forecast for Bengaluru Karnataka India";
  const out = shorten(long);
  assert.ok(out.length <= MAX_TITLE_CHARS + 1, out);
  assert.ok(out.endsWith("…"));
  assert.ok(!out.slice(0, -1).endsWith(" "));
  assert.equal(shorten("Short title"), "Short title");
});

test("chipLabel keeps the hostname separate from the title", () => {
  const l = chipLabel({ title: "Delhi Weather Today - Times of India", url: "https://timesofindia.indiatimes.com/x" });
  assert.deepEqual(l, { title: "Delhi Weather Today", host: "timesofindia.indiatimes.com" });
  assert.ok(!l.title.includes(l.host));
});
