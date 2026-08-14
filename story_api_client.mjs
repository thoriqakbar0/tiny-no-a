const required = (name) => {
  const value = process.env[name];
  if (!value) throw new Error(`missing ${name}`);
  return value;
};

const endpoint = required("MODAL_STORY_URL");
const tokenId = required("MODAL_PROXY_TOKEN_ID");
const tokenSecret = required("MODAL_PROXY_TOKEN_SECRET");
const prompt = process.argv.slice(2).join(" ").trim();

if (!prompt) {
  throw new Error("pass one story prompt after the script name");
}

const response = await fetch(endpoint, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Modal-Key": tokenId,
    "Modal-Secret": tokenSecret,
  },
  body: JSON.stringify({ prompt }),
});

if (!response.ok) {
  throw new Error(`story api returned ${response.status}: ${await response.text()}`);
}

const result = await response.json();
process.stdout.write(`${result.story}\n`);
