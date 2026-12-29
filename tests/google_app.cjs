// Exercise the supplied Apps Script endpoints against in-memory sheet rows.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const crypto = require('node:crypto');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const context = vm.createContext({
  Utilities: {
    DigestAlgorithm: {}, Charset: {},
    computeDigest: (_, text) => Array.from(crypto.createHash('sha256').update(text).digest()),
  },
  SpreadsheetApp: {flush() {}},
});
vm.runInContext(fs.readFileSync('evaluation/google_app/Code.gs', 'utf8'), context);
const html = fs.readFileSync('evaluation/google_app/Index.html', 'utf8');
new vm.Script(html.split('<script>')[1].split('</script>')[0]);
const schema = vm.runInContext('SCHEMA', context);
const config = {mode:'study', title:'Example', study_id:'test-v3', contact:'Test', include_reserve:false};
const db = {...data, Annotators:[], Responses:[]};
context.withLock_ = fn => fn();
context.readConfig_ = () => config;
context.table_ = (_, name) => db[name];
context.spreadsheet_ = () => ({
  getSheetByName(name) {
    return {
      getLastRow() { return db[name].length + 1; },
      getRange(row) {
        return {
          setNumberFormat() {},
          setValues([values]) {
            assert.equal(row, db[name].length + 2);
            db[name].push(Object.fromEntries(schema[name].map((k,i) => [k,values[i]])));
          },
        };
      },
    };
  },
});
const ratings = Object.fromEntries(vm.runInContext('DIMENSIONS', context).map(d =>
  [d, {score:1, reason:'', evidence:'', omission:false}]));
const tokens = ['a'.repeat(32), 'b'.repeat(32)];
for (const n of [30,60]) {
  config.include_reserve = n === 60;
  for (const [i, token] of tokens.entries()) {
    let state = context.startStudy(token);
    const order = JSON.parse(db.Orders[i].assigned_order_json);
    assert.equal(state.annotatorId, 'A00' + (i+1));
    assert.equal(state.total, n);
    assert.equal(state.completed, n === 30 ? 0 : 30);
    while (state.item) {
      assert.equal(state.item.id, order[state.completed]);
      const payload = {narrativeId:state.item.id, ratings};
      state = context.saveRating(token, payload);
      if (state.completed === 5) {
        assert.equal(context.saveRating(token, payload).result, 'already_saved');
        state = context.startStudy(token);
        assert.equal(state.completed, 5);
      }
    }
    assert.equal(state.completed, n);
    if (n === 30) {
      assert.throws(() => context.saveRating(token, {narrativeId:order[30], ratings}), /next assigned/);
    }
  }
  assert.equal(db.Responses.length, n * tokens.length);
}
assert.equal(db.Annotators.length, 2);
db.Narratives[0].narrative_text += ' edited';
assert.throws(() => context.startStudy(tokens[0]), /differ from Python export/);
console.log(JSON.stringify(db.Responses));
