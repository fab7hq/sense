You are inventing a realistic workspace that holds several projects, and the plans its team keeps for them: a monorepo or a root folder with one sub-folder per project, and one `plans/<project>/<plan>/plan.md` per piece of work.

The workspace's domain: {domain}. {description}

Invent one workspace in this domain (not one of these: {avoid}). Give it a one-line description, then {projects} projects it holds, each with a short name (lowercase, like a folder) and a one-line description, and {n} plans in all, spread over the projects: finished, active and proposed work of different sizes (a feature, a migration, a release, a refactor, an investigation, an operations change).

Plans of one project share vocabulary. Make two plans in different projects close in title and topic (for example both about search, or both about auth), so only the project tells them apart, and make two or three plans within one project close in topic, as real plans are.

For each plan give:
- slug: the folder name, lowercase with hyphens;
- title: plan.md's first heading;
- paragraph: the first paragraph after the title, as a team writes it (status, goal, scope), 2 to 4 sentences.
