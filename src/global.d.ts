declare module "*.wgsl" {
  const content: any;
  export default content;
}

declare module "ffjavascript" {
  export function buildBn128(singleThread?: boolean, plugins?: unknown): Promise<any>;
}
