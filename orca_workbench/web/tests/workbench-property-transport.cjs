// Compare server-reconstructed pages with the actual shared browser collector.
// --root REPO --fixtures-dir PRIVATE_DIR --projection-file PRIVATE_JSON --out EXTERNAL_JSON
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createRequire} = require('node:module');
const {pathToFileURL} = require('node:url');
const args = Object.fromEntries(process.argv.slice(2).reduce((all, value, i, array) => {
  if (i % 2 === 0) all.push([value.slice(2), array[i + 1]]);
  return all;
}, []));

async function main() {
  assert.ok(args.root && args['fixtures-dir'] && args['projection-file'] && args.out);
  const root = path.resolve(args.root), web = path.join(root, 'orca_workbench/web');
  const dependencyRequire = createRequire(path.join(web, 'package.json'));
  const {createServer} = await import(pathToFileURL(dependencyRequire.resolve('vite')).href);
  const server = await createServer({root: web, logLevel: 'error', server: {middlewareMode: true}});
  try {
    const {collectTableDatasets} = await server.ssrLoadModule('/src/workbenchModules/moduleSelectors.ts');
    const projections = JSON.parse(fs.readFileSync(args['projection-file'], 'utf8'));
    const report = {source_root: root, cases: []};
    for (const entry of projections.cases) {
      const fixture = JSON.parse(fs.readFileSync(path.join(args['fixtures-dir'], entry.case + '.json'), 'utf8'));
      const properties = fixture.properties;
      const tables = collectTableDatasets(properties, properties.property_keys);
      assert.deepEqual(entry.catalog.property_keys, properties.property_keys);
      assert.equal(entry.tables.length, tables.length);
      let rowCount = 0;
      tables.forEach((table, i) => {
        const actual = entry.tables[i];
        for (const key of ['id', 'propertyKey', 'path', 'columns', 'rows']) {
          assert.deepEqual(actual[key], table[key], `${entry.case}/${table.id}/${key}`);
        }
        assert.equal(actual.row_count, table.rows.length);
        let source = properties.properties[table.propertyKey];
        for (const segment of actual.segments) source = source[segment];
        assert.ok(Array.isArray(source));
        const positions = source.flatMap((row, index) => row !== null && typeof row === 'object' && !Array.isArray(row) ? [index] : []);
        assert.deepEqual(actual.source_rows, positions, `${entry.case}/${table.id}/source rows`);
        assert.equal(actual.all_rows_are_objects, positions.length === source.length);
        rowCount += table.rows.length;
      });
      report.cases.push({case: entry.case, tables: tables.length, rows: rowCount, complete_table_outputs_equal: true});
      console.log(`${entry.case}: ${tables.length} complete table datasets, ${rowCount} records match the browser collector`);
    }
    fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
  } finally {
    await server.close();
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
