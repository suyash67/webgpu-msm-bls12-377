/**
 * Jest transformer for .wgsl files. Loads them as raw strings so
 * `import shader from "./foo.template.wgsl"` works in tests the same
 * way it does under webpack (which uses raw-loader for .wgsl).
 *
 * Wired up in jest.config.ts via the `transform` map.
 */
module.exports = {
  process(src) {
    return { code: "module.exports = " + JSON.stringify(src) + ";" };
  },
};
