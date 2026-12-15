import { chromium } from 'playwright'
import { existsSync } from 'node:fs'

export function launchChrome(fallback = false) {
  const executablePath =
    process.env.CHROME_PATH ||
    (existsSync(chromium.executablePath())
      ? chromium.executablePath()
      : [
          '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
          '/usr/bin/google-chrome',
          '/usr/bin/chromium',
        ].find(p => existsSync(p)))
  return chromium.launch({
    executablePath,
    args: [fallback ? '--disable-webgl' : '--enable-unsafe-swiftshader'],
  })
}
